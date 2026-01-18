import argparse
import torch
from sklearn.cluster import KMeans
from tqdm import tqdm


def parse_option():
    parser = argparse.ArgumentParser("argument for noise generation")
    parser.add_argument("--alg", type=str, default='simclr')
    parser.add_argument("--dataset", type=str, default='cifar-10')
    parser.add_argument("--num_classes", type=str, default='runtime')
    # parser.add_argument("--")
    parser.add_argument("--save", type=str)
    parser.add_argument("--comment", type=str, default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eps", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--clusters", type=int, default=20)
    args = parser.parse_args()
    return args


def cal_closest_cluster(features, centers, old_clusters):
    from torch import nn
    clusters = []
    norm_centers = nn.functional.normalize(centers, dim=1)
    for i in range(len(features)):
        feature = features[i]
        # feature.shape is [1, 128]
        # centers.shape is [20, 128]
        feature = nn.functional.normalize(feature, dim=0)
        dist = torch.cosine_similarity(feature, norm_centers)
        # apply l2 distance
        # dist = torch.norm(feature - centers, dim=1)
        candidates = dist.argsort(descending=False)
        for cid in candidates:
            if cid != old_clusters[i]:
                cluster = cid
                break
        clusters.append(cluster)
        assert cluster != old_clusters[i]
    return torch.tensor(clusters)


def get_model_output(args, model, input, augmentation=False):
    feature, out = model(input)
    return feature

def get_centers(args, dataloader, model):
    features = []
    for imgs, labels in tqdm(dataloader, leave=False):
        imgs = imgs.to('cuda:0')
        with torch.no_grad():
            out = get_model_output(args, model, imgs)
            features.append(out.data.cpu())
    features = torch.cat(features, dim=0)
    kmeans = KMeans(n_clusters=args.clusters, n_init='auto')
    clusters = kmeans.fit_predict(features)
    centers = torch.tensor(kmeans.cluster_centers_)
    return centers, clusters, cal_closest_cluster(features, centers, clusters)
            


def main():
    args = parse_option()
