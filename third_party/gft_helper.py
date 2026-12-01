import os

import pandas as pd
import pytorch3d.ops
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from torch import nn, optim
import open3d as o3d

from pc_utils import *
from configs import get_cfg_defaults
from third_party import tent_helper, shot_helper

from extensions.chamfer_dist import  ChamferFunction

def knn(x, k):
    x = x.permute(0, 2, 1).contiguous()
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    d, idx = pairwise_distance.topk(k=k, dim=-1)   # (batch_size, num_points, k)

    return d, idx

def radius_denoising(data, K):
    b, n, _ = data.shape
    # d, idx = knn(data, K)
    d, idx, _ = pytorch3d.ops.knn_points(data, data, K=K)  # idx (B, N, K)
    w_values = torch.exp(- (d ** 2) / (0.01))
    idx0 = torch.arange(0, b, device=data.device).reshape((b, 1)).expand(-1, n * K).reshape((1, b * n * K))
    idx1 = torch.arange(0, n, device=data.device).reshape((1, n, 1)).expand(b, n, K).reshape((1, b * n * K))
    idx = idx.reshape((1, b * n * K))
    idx = torch.cat([idx0, idx1, idx], dim=0)  # (3, b * n * K)
    w = w_values.reshape(-1)
    W = torch.sparse_coo_tensor(idx, w, (b, n, n)).to_dense()
    W = (W + W.transpose(1, 2)) / 2
    degree = torch.sum(W, dim=2)
    Tau = torch.sum(degree, dim=1) / n * 0.6
    mask = degree > Tau.unsqueeze(-1)
    # num_false = (~mask).sum().item()
    # print('num_false', num_false/32)
    for i in range(b):
        replace = data[i,mask[i],:][0]
        data[i,~mask[i],:] = replace
    return data

@torch.no_grad()
def eig_vector(data, K):
    b, n, _ = data.shape
    # d, idx = knn(data, K)
    d, idx, _ = pytorch3d.ops.knn_points(data, data, K=K)  # idx (B, N, K)
    w_values = torch.exp(- (d ** 2) / (0.01))

    idx0 = torch.arange(0, b, device=data.device).reshape((b, 1)).expand(-1, n * K).reshape((1, b * n * K))
    idx1 = torch.arange(0, n, device=data.device).reshape((1, n, 1)).expand(b, n, K).reshape((1, b * n * K))
    idx = idx.reshape((1, b * n * K))
    idx = torch.cat([idx0, idx1, idx], dim=0)  # (3, b * n * K)

    w = w_values.reshape(-1)

    W = torch.sparse_coo_tensor(idx, w, (b, n, n)).to_dense()
    W = (W + W.transpose(1, 2)) / 2

    deg = torch.diag_embed(torch.sum(W, dim=2))
    laplacian = deg - W

    # u, v = torch.linalg.eig(laplacian)
    u, v = torch.linalg.eigh(laplacian)
    return v.real, laplacian, u.real

# @torch.no_grad()
# def eig_vector(data, K):
#     b, n, _ = data.shape
#     d, idx, _ = pytorch3d.ops.knn_points(data, data, K=K)
#     w_values = torch.exp(- (d ** 2) / (10000000))
#
#     idx0 = torch.arange(0, b, device=data.device).reshape((b, 1)).expand(-1, n * K).reshape((1, b * n * K))
#     idx1 = torch.arange(0, n, device=data.device).reshape((1, n, 1)).expand(b, n, K).reshape((1, b * n * K))
#     idx = idx.reshape((1, b * n * K))
#     idx = torch.cat([idx0, idx1, idx], dim=0)  # (3, b * n * K)
#
#     w = w_values.reshape(-1)
#
#     W = torch.sparse_coo_tensor(idx, w, (b, n, n)).to_dense()
#     W = (W + W.transpose(1, 2)) / 2
#
#     deg = torch.diag_embed(torch.sum(W, dim=2))
#     laplacian = deg - W
#
#     u, v = torch.linalg.eig(laplacian)
#     return v.real, laplacian, u.real

def gft(pc_ori, v):
    b, n, _ = pc_ori.shape
    x = torch.einsum('bij,bjk->bik', v.transpose(1, 2), pc_ori)  # (B, N, 3)
    return x

def igft(pc_ori, v):
    b, n, _ = pc_ori.shape
    x = torch.einsum('bij,bjk->bik', v, pc_ori)  # (B, N, 3)
    return x

def gft_coefficients(gft_result):
    gft_result = gft_result.squeeze(0).cpu().numpy()
    plt.figure(figsize=(6, 6))
    frequencies = np.arange(gft_result.shape[0])
    plt.plot(frequencies, gft_result[:, 0], label='x axis', color='b')
    plt.plot(frequencies, gft_result[:, 1], label='y axis', color='orange')
    plt.plot(frequencies, gft_result[:, 2], label='z axis', color='g')
    plt.xlabel('Frequency')
    plt.ylabel('Spectral Domain')
    plt.title('Graph Fourier Transform Coefficients')
    plt.legend()

    plt.ylim(-2, 2)
    output_path = f'./test/0'
    plt.savefig(output_path)

def create_gft_data(loader, cmd_args, gft_data_path, gft_v_path, gft_u_path):
    if cmd_args.corruption == 'upsampling':
        K = 20
    else:
        K = 10
    all_v, all_u, all_gft_result = [], [], []

    for i, data in enumerate(loader):
        inputs = data['pc'].cuda()
        optimdata = radius_denoising(inputs, K, cmd_args)
        v, laplacian, u = eig_vector(optimdata, K)
        gft_result = gft(inputs, v)

        all_v.append(v.cpu())
        all_u.append(u.cpu())
        all_gft_result.append(gft_result.cpu())
        print(f"Processing batch {i + 1}/{len(loader)}")

    np.save(gft_v_path, torch.cat(all_v).numpy())
    np.save(gft_u_path, torch.cat(all_u).numpy())
    np.save(gft_data_path, torch.cat(all_gft_result).numpy())

    print(f"{cmd_args.corruption} processing complete!")
    return torch.cat(all_v), torch.cat(all_u), torch.cat(all_gft_result)

def sht_pseudo_labels(x, model):
    try:
        feats = model(x, return_feature=True)['logit'].detach()
    except:
        feats = model(pc=x, return_feature=True)['logit'].detach()

    logits = model(x)['logit']
    probs = logits.softmax(dim=-1)

    centroids = (feats.T @ probs) / probs.sum(dim=0, keepdim=True)

    pseudo_labels = (F.normalize(feats, p=2, dim=-1) @ F.normalize(centroids, p=2, dim=0)).argmax(dim=-1)
    return pseudo_labels

@torch.enable_grad()  # ensure grads in possible no grad context for testing
def sht_forward_and_adapt(x, model, optimizer, pseudo_label):
    optimizer.zero_grad()
    with torch.no_grad():
        feats = model(x, return_feature=True)['logit'].detach()
    logits = model(x)['logit']

    pl_loss = F.cross_entropy(logits, pseudo_label)

    entropy_loss = tent_helper.softmax_entropy(logits).mean()

    softmax_out = F.softmax(logits, dim=-1)
    msoftmax = softmax_out.mean(dim=0)
    div_loss = torch.sum(msoftmax * torch.log(msoftmax + 1e-5))

    loss = 0.3 * pl_loss + entropy_loss + div_loss

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    return model

@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt(x, model, optimizer, pseudo_label):
    optimizer.zero_grad()
    logits = model(x)['logit']

    pl_loss = F.cross_entropy(logits, pseudo_label)

    entropy_loss = tent_helper.softmax_entropy(logits).mean()

    softmax_out = F.softmax(logits, dim=-1)
    msoftmax = softmax_out.mean(dim=0)
    div_loss = torch.sum(msoftmax * torch.log(msoftmax + 1e-5))

    loss = 0.3 * pl_loss + entropy_loss + div_loss

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    return model

def get_pseudo_labels(x, model, v_pooled):
    try:
        feats = model(x, return_feature=True)['logit'].detach()
    except:
        feats = model(pc=x, return_feature=True)['logit'].detach()
    logits = model(x)['logit']
    probs = logits.softmax(dim=-1)

    centroids = (feats.T @ probs) / probs.sum(dim=0, keepdim=True)

    centroids_v = (v_pooled.T @ probs) / probs.sum(dim=0, keepdim=True)

    pseudo_labels = (
            F.normalize(feats, p=2, dim=-1) @ F.normalize(centroids, p=2, dim=0)
    )


    pseudo_labels_v = (
            F.normalize(v_pooled, p=2, dim=-1) @ F.normalize(centroids_v, p=2, dim=0)
    )
    # a = 0.5
    mix_label = 0.99 * pseudo_labels.softmax(dim=-1) + 0.01 * pseudo_labels_v.softmax(dim=-1)
    return mix_label.argmax(dim=-1)

def get_pseudo_labels_hist(x, model, v_pooled, history_pool):
    try:
        feats = model(x, return_feature=True)['logit'].detach()
    except:
        feats = model(pc=x, return_feature=True)['logit'].detach()
    logits = model(x)['logit']
    probs = logits.softmax(dim=-1)

    _, feats_hist, v_pooled_hist, logits_hist = history_pool.get_feats_logits_pcs()

    # pcs_all = torch.cat([pcs, x], dim=0)
    feats_all = torch.cat([feats_hist, feats], dim=0)
    v_pooled_all = torch.cat([v_pooled_hist, v_pooled], dim=0)
    logits_all = torch.cat([logits_hist, probs], dim=0)

    centroids = (feats_all.T @ logits_all) / probs.sum(dim=0, keepdim=True)

    centroids_v = (v_pooled_all.T @ logits_all) / probs.sum(dim=0, keepdim=True)

    pseudo_labels = (
            F.normalize(feats_all, p=2, dim=-1) @ F.normalize(centroids, p=2, dim=0)
    )

    pseudo_labels_v = (
            F.normalize(v_pooled_all, p=2, dim=-1) @ F.normalize(centroids_v, p=2, dim=0)
    )
    # a = 0.5
    mix_label = 0.99 * pseudo_labels.softmax(dim=-1) + 0.01 * pseudo_labels_v.softmax(dim=-1)
    return mix_label[-1].argmax(dim=-1).unsqueeze(0), logits_all

def gps_embedding(v, u):
    u = u[:, 1:]
    lambda_inv_sqrt = 1.0 / torch.sqrt(u)  # (32, 1023)
    v = v[:, :, 1:]  # (32, 1024, 1023)

    gps_embedding = v * lambda_inv_sqrt.unsqueeze(1)  # (32, 1024, 1023)

    return gps_embedding

def set_bn_eval(m):
    if isinstance(m, nn.modules.batchnorm._BatchNorm):
        m.eval()

def configure_bn_layer(args, m):
    m.requires_grad_(True)
    if not isinstance(m, nn.BatchNorm1d) or args.DATALOADER.batch_size > 1:
        m.track_running_stats = False
        m.running_mean = None
        m.running_var = None

def configure_model(cfg, model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            configure_bn_layer(cfg, m)
    m = list(model.modules())[-1]
    m.eval()
    m.requires_grad_(False)
    return model

def collect_params(model):
    params, names = [], []
    for nm, m in model.named_modules():
        for np, p in m.named_parameters():
            p.requires_grad = True # for SHOT
            if not f"{nm}.{np}" in names:
                params.append(p)
                names.append(f"{nm}.{np}")
    return params, names

def gft_tta(i, inp, model, adapt, cfg, cmd_args, label):
    model.eval()
    input = inp['pc'].cuda()
    k = 10
    input = radius_denoising(input, k).cuda()
    v, laplacian, u = eig_vector(input, k)
    gft_data = gft(input, v).cuda()
    b, n, c = gft_data.shape
    masked_x_gft = gft_data[:, :cmd_args.unmask, :]
    masked_part = gft_data[:, cmd_args.unmask:, :]
    v_pooled = v.max(dim = 2)[0]
    # y_final = torch.cat([masked_x_gft, masked_part], dim=1)
    # y_optim = igft(y_final, v)

    B = torch.zeros(b, cmd_args.unmask, c).cuda()
    B.requires_grad_(True)

    optimizer_input = torch.optim.AdamW([B], lr=1e-4)
    optimizer_model = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for epoch in range(cmd_args.iter):
        with torch.enable_grad():
            y = masked_x_gft + B
            y_final = torch.cat([y, masked_part], dim=1)
            y_optim = igft(y_final, v)

            if ((epoch+1) % 5) != 0:

                outputs = model(y_optim)['logit']
                pseudo_label = get_pseudo_labels(y_optim, model, v_pooled)

                pl_loss = F.cross_entropy(outputs, pseudo_label)

                dist1, dist2 = ChamferFunction.apply(y_optim, input)
                cd_loss = dist2.mean()

                entropy_loss = tent_helper.softmax_entropy(outputs).mean()

                # divergence loss
                softmax_out = F.softmax(outputs, dim=-1)
                msoftmax = softmax_out.mean(dim=0)
                div_loss = torch.sum(msoftmax * torch.log(msoftmax + 1e-5))


                # loss = pl_loss + cmd_args.beta1 * (entropy_loss +  div_loss) + cmd_args.beta2 * cd_loss
                loss = 0.3 * pl_loss + 0.1 * (entropy_loss + div_loss) + 1000 * cd_loss
                # print(f"iter:'{epoch}'--pl_loss:{pl_loss}'--entropy_loss:'{entropy_loss}'")
                loss.backward()
                optimizer_input.step()
                optimizer_input.zero_grad()

            else:
                model.train()
                if b == 1:
                    model.apply(set_bn_eval)
                pseudo_label = get_pseudo_labels(y_optim, model, v_pooled)
                model = forward_and_adapt(y_optim, model, optimizer_model, pseudo_label)
                model.eval()
    inp['pc'] = y_optim.detach()
    return inp, model

def create_mask(b, n, p, unmask):
    mask = torch.zeros(n, dtype=torch.int).cuda()
    mask[:unmask] = 1
    mask = mask.unsqueeze(0).unsqueeze(-1)
    mask = mask.expand(b, -1, p)
    return mask

def save_ply(tensor, path):
    points = tensor.cpu().numpy()
    point_cloud = o3d.geometry.PointCloud()
    # 将 NumPy 数组转换为 Open3D 点云格式
    point_cloud.points = o3d.utility.Vector3dVector(points)
    # 保存为 PLY 文件
    o3d.io.write_point_cloud(path, point_cloud)


