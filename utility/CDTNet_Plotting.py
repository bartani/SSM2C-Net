from tqdm import tqdm
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt

def extract_features_modality(model, loader, device):    
    gap = torch.nn.AdaptiveAvgPool2d((1,1))
    loop = tqdm(loader, leave=True)

    feats_MRI = []
    feats_CT = []
    with torch.no_grad():
        for idx, (mri, ct) in enumerate(loop):            
            # if idx==200:
            #     break
            mri, ct = mri.to(device), ct.to(device)
            ana_m, logits_m, feat_m = model(mri)
            ana_c, logits_c, feat_c = model(ct)
            feat_m = gap(feat_m); feat_c = gap(feat_c); 
            feat_m = feat_m.view(feat_m.size(0), -1) ; feat_c = feat_c.view(feat_c.size(0), -1) 
 
            feats_MRI.append(feat_m.cpu())
            feats_CT.append(feat_c.cpu())

    feats_MRI = torch.cat(feats_MRI, dim=0)
    feats_CT = torch.cat(feats_CT, dim=0)
    return feats_MRI, feats_CT

def extract_features_anatomy(model, loader, device):
    loop = tqdm(loader, leave=True)

    feats_MRI = []
    feats_CT = []
    with torch.no_grad():
        for idx, (mri, ct) in enumerate(loop):      
            if idx==5:
                break
            mri, ct = mri.to(device), ct.to(device)

            ana_m, logits_m, feat_m = model(mri)
            ana_c, logits_c, feat_c = model(ct)

            ana_m = ana_m.view(ana_m.size(0), -1) ; ana_c = ana_c.view(ana_c.size(0), -1) 

            ana_m = F.normalize(ana_m, dim=1)
            ana_c = F.normalize(ana_c, dim=1)
 
            feats_MRI.append(ana_m.cpu())
            feats_CT.append(ana_c.cpu())

    feats_MRI = torch.cat(feats_MRI)
    feats_CT = torch.cat(feats_CT)
    return feats_MRI, feats_CT

def run_tsne(mri_feats, ct_feats):
    # build labels
    labels = np.array([0]*len(mri_feats) + [1]*len(ct_feats))

    # stack feature vectors
    X = np.vstack([mri_feats, ct_feats])   # [N,128]

    # run t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=100)
    X_2d = tsne.fit_transform(X)

    return X_2d, labels

def plot_tsne(X_2d, labels):
    plt.figure(figsize=(8, 6))

    # MRI = blue | CT = red
    plt.scatter(
        X_2d[labels==0, 0], 
        X_2d[labels==0, 1],
        s=25, alpha=0.7, label="MRI", edgecolors='none'
    )

    plt.scatter(
        X_2d[labels==1, 0], 
        X_2d[labels==1, 1],
        s=25, alpha=0.7, label="CT", edgecolors='none'
    )

    plt.legend()
    # plt.title("t-SNE of MRI vs CT Embeddings (128-D → 2D)")
    # plt.xlabel("t-SNE Dimension 1")
    # plt.ylabel("t-SNE Dimension 2")
    plt.tight_layout()
    plt.savefig("features_modality_ab.png", dpi=300, bbox_inches='tight')
    # plt.show()

def plot_modality_orth(model, loader, device):
    mri_feats , ct_feats  = extract_features_modality(model, loader, device)
    X_2d, labels = run_tsne(mri_feats.numpy(), ct_feats.numpy())
    plot_tsne(X_2d, labels)

def retrieval_accuracy(rank, k):
    correct = 0
    for i in range(rank.shape[0]):
        if i in rank[i,k]:
            correct+=1
    return correct/rank.shape[0]

def plot_anatomy(model, loader, device):
    mri_feats , ct_feats  = extract_features_anatomy(model, loader, device)
    print(mri_feats.shape , ct_feats.shape)
    similarity = torch.mm(mri_feats, ct_feats.t())
    # similarity = similarity.numpy()

    print(similarity.shape)

    rank = similarity.argsort(dim=1, descending=True)
    
    top_1 = retrieval_accuracy(rank, 1)
    top_5 = retrieval_accuracy(rank, 5)
    top_10 = retrieval_accuracy(rank, 10)

    print(top_1, top_5, top_10)

    # plt.rcParams.update({
    #     "font.size":16,
    #     "font.family":"Times New Roman"
    # })

    # fig = plt.figure(figsize=(7,6))
    # im = plt.imshow(
    #     similarity,
    #     cmap="viridis",
    #     origin="lower",
    #     aspect="auto",
    #     interpolation="nearest",
    #     vmin=0,
    #     vmax=1
    # )

    # cbar = plt.colorbar(im)
    # cbar.set_label("CosinSimilarity", fontsize=16)

    # plt.xlabel("CT slce index", fontsize=14)
    # plt.ylabel("MRI slce index", fontsize=14)


    # plt.tight_layout()
    # plt.savefig("similarity.pdf", dpi=600, bbox_inches='tight')

    # X_2d, labels = run_tsne(mri_feats.numpy(), ct_feats.numpy())
    # plot_tsne(X_2d, labels)