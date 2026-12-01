import os

import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from torch import nn, optim


from pc_utils import *
from configs import get_cfg_defaults
import main
from third_party import tent_helper, shot_helper

from extensions.chamfer_dist import  ChamferFunction

def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    d, idx = pairwise_distance.topk(k=k, dim=-1)   # (batch_size, num_points, k)

    return d, idx

def radius_denoising(data, K):
    b, n, _ = data.shape

    d, idx = knn(data.permute(0, 2, 1).contiguous(), K)  # idx (B, N, K)
    w_values = torch.exp(- (d ** 2) / (1))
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
    for i in range(b):
        replace = data[i,mask[i],:][0]
        data[i,~mask[i],:] = replace
    return data

@torch.no_grad()
def eig_vector(data, K):
    b, n, _ = data.shape
    d, idx = knn(data.permute(0, 2, 1).contiguous(), K)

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

    u, v = torch.linalg.eig(laplacian)
    return v.real, laplacian, u.real


def gft(pc_ori, v):
    b, n, _ = pc_ori.shape
    x = torch.einsum('bij,bjk->bik', v.transpose(1, 2), pc_ori)  # (B, N, 3)
    return x

def igft(pc_ori, v):
    b, n, _ = pc_ori.shape
    x = torch.einsum('bij,bjk->bik', v, pc_ori)  # (B, N, 3)
    return x

def gft_coefficients(gft_result, cmd_args):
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
    output_path = f'./gftimg/Ground-Truth'
    plt.savefig(output_path)

# def create_gft_data(loader, cmd_args, gft_data_path, gft_v_path, gft_u_path):
#     if cmd_args.corruption == 'upsampling':
#         K = 20
#     else:
#         K = 10
#     all_v, all_u, all_gft_result = [], [], []
#
#     for i, data in enumerate(loader):
#         inputs = data['pc'].cuda()
#         optimdata = radius_denoising(inputs, K)
#         v, laplacian, u = eig_vector(optimdata, K)
#         gft_result = gft(inputs, v)
#
#         all_v.append(v.cpu())
#         all_u.append(u.cpu())
#         all_gft_result.append(gft_result.cpu())
#         print(f"Processing batch {i + 1}/{len(loader)}")
#
#     np.save(gft_v_path, torch.cat(all_v).numpy())
#     np.save(gft_u_path, torch.cat(all_u).numpy())
#     np.save(gft_data_path, torch.cat(all_gft_result).numpy())
#
#     print(f"{cmd_args.corruption} processing complete!")
#     return torch.cat(all_v), torch.cat(all_u), torch.cat(all_gft_result)

def create_gft_data(loader, cmd_args, gft_data_path, gft_v_path, gft_u_path):
    K = 10
    total_size = len(loader.dataset)

    # 初始化内存映射文件，以支持逐批次写入
    first_batch = next(iter(loader))
    _, n_points, _ = first_batch['pc'].shape

    # 使用内存映射文件来保存数据，以支持逐批次写入
    gft_data_memmap = np.lib.format.open_memmap(
        gft_data_path, mode='w+', dtype='float32', shape=(total_size, n_points, 3)
    )
    gft_v_memmap = np.lib.format.open_memmap(
        gft_v_path, mode='w+', dtype='float32', shape=(total_size, n_points, n_points)
    )
    gft_u_memmap = np.lib.format.open_memmap(
        gft_u_path, mode='w+', dtype='float32', shape=(total_size, n_points)
    )

    start_idx = 0
    for i, data in enumerate(loader):
        batch_size = data['pc'].shape[0]  # 获取当前批次大小（处理最后一个批次）

        inputs = data['pc'].cuda()
        # optimdata = radius_denoising(inputs, K)
        v, laplacian, u = eig_vector(inputs, K)
        gft_result = gft(inputs, v)

        end_idx = start_idx + batch_size

        # 将结果追加到内存映射文件中
        gft_data_memmap[start_idx:end_idx] = gft_result.cpu().numpy()
        gft_v_memmap[start_idx:end_idx] = v.cpu().numpy()
        gft_u_memmap[start_idx:end_idx] = u.cpu().numpy()

        # 更新索引
        start_idx = end_idx

        # 删除不再使用的变量并清空缓存（如有需要）
        del inputs, v, u, gft_result
        if i % 10 == 0:  # 每10次清理一次缓存
            torch.cuda.empty_cache()

        print(f"Processing batch {i + 1}/{len(loader)}")

    # 确保文件写入完成
    gft_data_memmap.flush()
    gft_v_memmap.flush()
    gft_u_memmap.flush()

    print(f"{cmd_args.corruption} processing complete!")
    return gft_data_memmap, gft_v_memmap, gft_u_memmap


@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt(x, v_pooled, model, optimizer, cmd_args, epoch):
    optimizer.zero_grad()
    logits = model(x)['logit']
    with torch.no_grad():
        pseudo_labels = get_pseudo_labels(x, model,v_pooled, epoch)
    pl_loss = F.cross_entropy(logits, pseudo_labels)

    entropy_loss = tent_helper.softmax_entropy(logits).mean()

    softmax_out = F.softmax(logits, dim=-1)
    msoftmax = softmax_out.mean(dim=0)
    div_loss = torch.sum(msoftmax * torch.log(msoftmax + 1e-5))

    # loss = pl_loss + cmd_args.beta3 * (div_loss + entropy_loss)
    loss = 0.3 * pl_loss + 1 * (div_loss + entropy_loss)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    return model

def get_pseudo_labels(x, model, v_pooled, epoch):
    # feats = v_pooled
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

    mix_label = 0.5 * pseudo_labels.softmax(dim=-1) + 0.5 * pseudo_labels_v.softmax(dim=-1)
    return mix_label.argmax(dim=-1)

def gft_tta(i, inp, gft_data, v, model, adapt, cfg, cmd_args):
    input = inp['pc']
    b, n, c = gft_data.shape
    masked_x_gft = gft_data[:, :cmd_args.unmask, :]
    masked_part = gft_data[:, cmd_args.unmask:, :]
    v_pooled = v.max(dim = 2)[0]
    # y_final = torch.cat([masked_x_gft, masked_part], dim=1)
    # y_optim = igft(y_final, v)

    B = torch.zeros(b, cmd_args.unmask, c).cuda()
    B.requires_grad_(True)
    #
    optimizer_input = torch.optim.AdamW([B], lr=cmd_args.gft_lr)
    optimizer_model = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for epoch in range(cmd_args.iter):
        with torch.enable_grad():
            y = masked_x_gft + B
            y_final = torch.cat([y, masked_part], dim=1)
            y_optim = igft(y_final, v)

            if ((epoch+1) % 5) != 0:
                outputs = model(y_optim)['logit']
                pseudo_label = get_pseudo_labels(y_optim, model, v_pooled, epoch)

                pl_loss = F.cross_entropy(outputs, pseudo_label)

                dist1, dist2 = ChamferFunction.apply(y_optim, input)
                cd_loss = dist2.mean()

                entropy_loss = tent_helper.softmax_entropy(outputs).mean()

                # divergence loss
                softmax_out = F.softmax(outputs, dim=-1)
                msoftmax = softmax_out.mean(dim=0)
                div_loss = torch.sum(msoftmax * torch.log(msoftmax + 1e-5))


                # loss = pl_loss + cmd_args.beta1 * (entropy_loss +  div_loss) + cmd_args.beta2 * cd_loss
                loss = 0.3 * pl_loss + 1 * (entropy_loss + div_loss) + 1000 * cd_loss
                # print(f"iter:'{epoch}'--pl_loss:{pl_loss}'--entropy_loss:'{entropy_loss}'")
                loss.backward()
                optimizer_input.step()
                optimizer_input.zero_grad()

            else:
                model.train()
                model = forward_and_adapt(y_optim, v_pooled, model, optimizer_model, cmd_args, epoch)
                model.eval()
    # if i == 0:
    #     before = inp['pc'][1].cpu().numpy()
    #     save_path0 = f'./img/op.npy'
    #     os.makedirs(os.path.dirname(save_path0), exist_ok=True)
    #     np.save(save_path0, before)
    inp['pc'] = y_optim.detach()
    return inp, model

def create_mask(b, n, p, unmask):
    mask = torch.zeros(n, dtype=torch.int).cuda()
    mask[:unmask] = 1
    mask = mask.unsqueeze(0).unsqueeze(-1)
    mask = mask.expand(b, -1, p)
    return mask




