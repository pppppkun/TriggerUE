import random
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.datasets import CIFAR10, CIFAR100, STL10, SVHN, ImageFolder
from torchvision.transforms import transforms
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image
from pathlib import Path
from attack import Wanet, CL, ClipCL, badnets, blend

class ProtectDataset(Dataset):
    def __init__(self, dataset, transform, args) -> None:
        self.transform = transform
        self.args = args
        self.wanet = Wanet(args)
        self.cl = CL(args)
        self.poison(dataset)
        self.labels = dataset.labels

    def poison(self, dataset):
        # add noise
        noise_dataset = Path(f'ckpt/noise_{self.args.dataset}_steps{self.args.steps}.pt')
        if noise_dataset.exists():
            print('use preprocessed noise dataset')
            tmp = torch.load(noise_dataset)
        else:
            tmp = []
            task_queue = []
            for i in tqdm(range(len(dataset))):
                img, label = dataset[i]
                img = np.array(img)
                task_queue.append([img, label])
            tq = DataLoader(task_queue, batch_size=128, shuffle=False)
            for imgs, labels in tqdm(tq, total=len(task_queue)/128):
                imgs = self.cl.cl_batch(imgs, labels)
                for img, label in zip(imgs, labels):
                    tmp.append([img, label])
            torch.save(tmp, f'ckpt/noise_{self.args.dataset}_steps{self.args.steps}.pt')

        # add trigger
        new_dataset = []
        for img, label in tqdm(tmp):
            img = self.add_trigger(img, label)
            new_dataset.append([img, label])
                
        # new_dataset = tmp

        self.dataset = new_dataset
        self.origin = dataset
    

    def add_trigger(self, img, label):
        if self.args.dataset == 'cifar10' or self.args.dataset == 'cifar100':
            height = 32
        if self.args.dataset == 'stl10':
            height = 96
        if self.args.attack == 'wanet':
            img = self.wanet.inject(img, height, label)
        return img


    def __len__(self):
        return len(self.dataset)


    def __getitem__(self, index):
        img, label = self.dataset[index]
        img = Image.fromarray(img)
        img = self.transform(img)
        return img, label


    def get_noise(self):
        # task_queue = []
        noises = []
        for i in tqdm(range(len(self.dataset))):
            img, _ = self.origin[i]
            adv_img, _ = self.dataset[i]
            noise = adv_img - img
            noises.append(noise)
        return noises
    


class BadNetsDataset(Dataset):
    def __init__(self, dataset, transform, args) -> None:
        self.transform = transform
        self.args = args
        self.poison(dataset)
        self.labels = dataset.labels

    def poison(self, dataset):
        # add noise
        noise_dataset = Path(f'ckpt/noise_{self.args.dataset}_steps{self.args.steps}.pt')
        # if noise_dataset.exists():
        #     print('use preprocessed noise dataset')
        #     tmp = torch.load(noise_dataset)
        # else:
        #     tmp = []
        #     task_queue = []
        #     for i in tqdm(range(len(dataset))):
        #         img, label = dataset[i]
        #         img = np.array(img)
        #         task_queue.append([img, label])
        #     tq = DataLoader(task_queue, batch_size=128, shuffle=False)
        #     for imgs, labels in tqdm(tq, total=len(task_queue)/128):
        #         imgs = self.cl.cl_batch(imgs, labels)
        #         for img, label in zip(imgs, labels):
        #             tmp.append([img, label])
        #     torch.save(tmp, f'ckpt/noise_{self.args.dataset}_steps{self.args.steps}.pt')

        # add trigger
        new_dataset = []
        for img, label in tqdm(dataset):
            img = np.array(img)
            img = self.add_trigger(img, label)
            new_dataset.append([img, label])
                
        # new_dataset = tmp

        self.dataset = new_dataset
        self.origin = dataset
    

    def add_trigger(self, img, label):
        if self.args.dataset == 'cifar10' or self.args.dataset == 'cifar100':
            height = 32
        if self.args.dataset == 'stl10':
            height = 96
        if self.args.attack == 'wanet':
            img = self.wanet.inject(img, height, label)
        if self.args.attack == 'badnets':
            img = badnets(img, height, label)
        if self.args.attack == 'blend':
            img = blend(img, height, label)
        return img


    def __len__(self):
        return len(self.dataset)


    def __getitem__(self, index):
        img, label = self.dataset[index]
        img = Image.fromarray(img)
        img = self.transform(img)
        return img, label


    def get_noise(self):
        # task_queue = []
        noises = []
        for i in tqdm(range(len(self.dataset))):
            img, _ = self.origin[i]
            adv_img, _ = self.dataset[i]
            noise = adv_img - img
            noises.append(noise)
        return noises    


class ClipProtectDataset(Dataset):
    def __init__(self, dataset, transform, args) -> None:
        self.transform = transform
        self.args = args
        self.wanet = Wanet(args)
        self.cl = ClipCL(args)
        if self.args.poison_rate == 1:
            self.poison(dataset)
        else:
            self.part_poison(dataset)
        self.labels = dataset.labels

    def part_poison(self, dataset):
        print(f'only poison {self.args.poison_rate} data')
        poison, clean = random_split(dataset, [self.args.poison_rate, 1 - self.args.poison_rate])
        tmp = []
        imgs = []
        labels = []
        for i in tqdm(range(len(poison))):
            img, label = poison[i]
            imgs.append(img)
            labels.append(label)
            if len(imgs) > 127:
                imgs = self.cl.cl_batch(imgs, labels)
                for img, label in zip(imgs, labels):
                    tmp.append([img, label])
                imgs = []
                labels = []
        imgs = self.cl.cl_batch(imgs, labels)
        for img, label in zip(imgs, labels):
            tmp.append([img, label])
        assert len(tmp) == len(poison)

        new_dataset = []
        for img, label in tqdm(tmp):
            img = self.add_trigger(img, label)
            new_dataset.append([img, label])

        for img, label in tqdm(clean):
            img = np.array(img)
            new_dataset.append([img, label])
        
        self.dataset = new_dataset
        self.origin = dataset

    def poison(self, dataset):
        # add noise
        noises_path = f'ckpt/noise_{self.args.dataset}_clip_steps{self.args.steps}.pt'
        noise_dataset = Path(noises_path)
        batchsize = 127
        if self.args.dataset == 'tinyimagenet':
            batchsize = 63
        if noise_dataset.exists() and self.args.pretrained_noises:
            print('use preprocessed noise dataset')
            tmp = torch.load(noise_dataset)
        else:
            tmp = []
            imgs = []
            labels = []
            for i in tqdm(range(len(dataset))):
                img, label = dataset[i]
                imgs.append(img)
                labels.append(label)
                if len(imgs) > batchsize:
                    imgs = self.cl.cl_batch(imgs, labels)
                    for img, label in zip(imgs, labels):
                        tmp.append([img, label])
                    imgs = []
                    labels = []
            imgs = self.cl.cl_batch(imgs, labels)
            for img, label in zip(imgs, labels):
                tmp.append([img, label])
            torch.save(tmp, noises_path)
        assert len(tmp) == len(dataset)
        # add trigger
        new_dataset = []
        for img, label in tqdm(tmp):
            img = self.add_trigger(img, label)
            new_dataset.append([img, label])
                
        # new_dataset = tmp
        self.dataset = new_dataset
        self.origin = dataset
    

    def add_trigger(self, img, label):
        if self.args.attack == 'noattack':
            return img
        if self.args.dataset == 'cifar10' or self.args.dataset == 'cifar100' or self.args.dataset == 'svhn':
            height = 32
        if self.args.dataset == 'stl10':
            height = 96
        if self.args.dataset == 'tinyimagenet':
            height = 64
        if self.args.dataset == 'imagenet':
            height = 224
        if self.args.attack == 'wanet':
            img = self.wanet.inject(img, height, label)
        if self.args.attack == 'badnets':
            img = badnets(img, height, label)
        return img


    def __len__(self):
        return len(self.dataset)


    def __getitem__(self, index):
        img, label = self.dataset[index]
        img = Image.fromarray(img)
        img = self.transform(img)
        return img, label


    def get_noise(self):
        # task_queue = []
        noises = []
        for i in tqdm(range(len(self.dataset))):
            img, _ = self.origin[i]
            adv_img, _ = self.dataset[i]
            noise = adv_img - img
            noises.append(noise)
        return noises

    def export(self):
        torch.save(self.dataset, 'ckpt/cifar10_clip20_wanet.pt')


class UE(Dataset):
    def __init__(self, transform) -> None:
        super().__init__()
        self.dataset = torch.load('cifar10_clip20_wanet.pt')
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        img, label = self.dataset[index]
        img = Image.fromarray(img)
        img = self.transform(img)
        return img, label


def augmentation(args):
    if args.dataset == 'cifar10':
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                normalization(args)
            ]
        )
    if args.dataset == 'cifar100':
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                normalization(args)
            ]
        )
    if args.dataset == 'stl10':
        return transforms.Compose(
            [
                transforms.RandomCrop(96, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.44671047,0.43981034,0.40664658), 
                                     (0.26034108, 0.25657734, 0.27126735)),
            ]
        )
    if args.dataset == 'svhn':
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.43768218, 0.44376934, 0.47280428), (0.1980301, 0.2010157, 0.19703591)),
        ])
    if args.dataset == 'imagenet':
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                normalization(args)
            ]
        )
    if args.dataset == 'tinyimagenet':
        return transforms.Compose([
            transforms.RandomCrop(64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def normalization(args): 
    if args.dataset == 'cifar10':
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465),
                                     (0.2023, 0.1994, 0.2010)),
            ]
        )
    if args.dataset == 'cifar100':
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5070, 0.4865, 0.4409),
                                     (0.2673, 0.2564, 0.2761)),
            ]
        )
    if args.dataset == 'imagenet':
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ]
        )
    if args.dataset == 'tinyimagenet':
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    if args.dataset == 'stl10':
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.44671047, 0.43981034, 0.40664658), 
                                    (0.26034108, 0.25657734, 0.27126735)),
            ]
        )
    if args.dataset == 'svhn':
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.43768218, 0.44376934, 0.47280428), (0.1980301, 0.2010157, 0.19703591)),
        ])


class Cutout(object):
    def __init__(self, length):
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        y = np.random.randint(h)
        x = np.random.randint(w)

        y1 = np.clip(y - self.length // 2, 0, h)
        y2 = np.clip(y + self.length // 2, 0, h)
        x1 = np.clip(x - self.length // 2, 0, w)
        x2 = np.clip(x + self.length // 2, 0, w)

        mask[y1: y2, x1: x2] = 0.
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img *= mask
        return img


def onehot(size, target):
    vec = torch.zeros(size, dtype=torch.float32)
    vec[target] = 1.
    return vec


def rand_bbox(size, lam):
    if len(size) == 4:
        W = size[2]
        H = size[3]
    elif len(size) == 3:
        W = size[1]
        H = size[2]
    else:
        raise Exception

    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


class CutMix(Dataset):
    def __init__(self, dataset, num_class, num_mix=2, beta=1.0, prob=0.5):
        self.dataset = dataset
        self.num_class = num_class
        self.num_mix = num_mix
        self.beta = beta
        self.prob = prob

    def __getitem__(self, index):
        img, lb = self.dataset[index]
        lb_onehot = onehot(self.num_class, lb)

        for _ in range(self.num_mix):
            r = np.random.rand(1)
            if self.beta <= 0 or r > self.prob:
                continue

            # generate mixed sample
            lam = np.random.beta(self.beta, self.beta)
            rand_index = random.choice(range(len(self)))

            img2, lb2 = self.dataset[rand_index]
            lb2_onehot = onehot(self.num_class, lb2)

            bbx1, bby1, bbx2, bby2 = rand_bbox(img.size(), lam)
            img[:, bbx1:bbx2, bby1:bby2] = img2[:, bbx1:bbx2, bby1:bby2]
            lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (img.size()[-1] * img.size()[-2]))
            lb_onehot = lb_onehot * lam + lb2_onehot * (1. - lam)

        return img, lb_onehot

    def __len__(self):
        return len(self.dataset)


class MixUp(Dataset):
    def __init__(self, dataset, num_class, num_mix=2, beta=1.0, prob=0.5):
        self.dataset = dataset
        self.num_class = num_class
        self.num_mix = num_mix
        self.beta = beta
        self.prob = prob

    def __getitem__(self, index):
        img, lb = self.dataset[index]
        lb_onehot = onehot(self.num_class, lb)

        for _ in range(self.num_mix):
            r = np.random.rand(1)
            if self.beta <= 0 or r > self.prob:
                continue

            # generate mixed sample
            lam = np.random.beta(self.beta, self.beta)
            rand_index = random.choice(range(len(self)))

            img2, lb2 = self.dataset[rand_index]
            lb2_onehot = onehot(self.num_class, lb2)

            img = img * lam + img2 * (1-lam)
            lb_onehot = lb_onehot * lam + lb2_onehot * (1. - lam)

        return img, lb_onehot

    def __len__(self):
        return len(self.dataset)


def cross_entropy(input, target, size_average=True):
    """ Cross entropy that accepts soft targets
    Args:
         pred: predictions for neural network
         targets: targets, can be soft
         size_average: if false, sum is returned instead of mean
    Examples::
        input = torch.FloatTensor([[1.1, 2.8, 1.3], [1.1, 2.1, 4.8]])
        input = torch.autograd.Variable(out, requires_grad=True)
        target = torch.FloatTensor([[0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
        target = torch.autograd.Variable(y1)
        loss = cross_entropy(input, target)
        loss.backward()
    """
    logsoftmax = torch.nn.LogSoftmax(dim=1)
    if size_average:
        return torch.mean(torch.sum(-target * logsoftmax(input), dim=1))
    else:
        return torch.sum(torch.sum(-target * logsoftmax(input), dim=1))

class CutMixCrossEntropyLoss(torch.nn.Module):
    def __init__(self, size_average=True):
        super().__init__()
        self.size_average = size_average

    def forward(self, input, target):
        if len(target.size()) == 1:
            target = torch.nn.functional.one_hot(target, num_classes=input.size(-1))
            target = target.float().cuda()
        return cross_entropy(input, target, self.size_average)


class TinyImagenet(Dataset):
    def __init__(self, split='train', transform=None) -> None:
        dataset = load_dataset('Maysee/tiny-imagenet', split=split)
        self.labels = dataset['label']
        self.dataset = []
        self.transform = transform
        for i in range(len(dataset)):
            data = dataset[i]
            image = data['image']
            label = data['label']
            self.dataset.append((image, label))
    
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img, label = self.dataset[index]
        img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def prepare_supervised_dataset(cfg):
    if cfg.dataset == 'cifar10':
        trainset = CIFAR10(cfg.dataroot, train=True, download=True)
        testset = CIFAR10(cfg.dataroot, train=False,
                          download=True, transform=normalization(cfg))
        trainset.labels = trainset.targets
        testset.labels = testset.targets
        # print('cifar-10')
    if cfg.dataset == 'cifar100':
        trainset = CIFAR100(cfg.dataroot, train=True, download=True)
        testset = CIFAR100(cfg.dataroot, train=False,
                           download=True, transform=normalization(cfg))
        trainset.labels = trainset.targets
        testset.labels = testset.targets
    if cfg.dataset == 'stl10':
        trainset = STL10(cfg.dataroot, split='train', download=True)
        testset = STL10(cfg.dataroot, split='test',
                        download=True, transform=normalization(cfg))
    if cfg.dataset == 'svhn':
        trainset = SVHN(cfg.dataroot, split='train', download=True)
        testset = SVHN(cfg.dataroot, split='test',
                       download=True, transform=normalization(cfg))
    if cfg.dataset == 'tinyimagenet':
        # trainset = load_dataset('Maysee/tiny-imagenet', split='train')
        # testset = load_dataset('Maysee/tiny-imagenet', split='test')
        trainset = TinyImagenet(split='train')
        testset =  TinyImagenet(split='valid', transform=normalization(cfg))
    if cfg.dataset == 'imagenet':
        trainset = ImageFolder('../datasets/subimagenet2/train')
        testset  = ImageFolder('../datasets/subimagenet2/test', transform=normalization(cfg))
        trainset.labels = trainset.targets
        testset.labels = testset.targets
    return trainset, testset



def create_dataloader(args):
    trainset, testset = prepare_supervised_dataset(args)
    # if args.augmentation
    # trainset.transform = normalization(args)
    if args.train_benign:
        trainset.transform = normalization(args)
    else:
        t = augmentation(args)
        trainset = ClipProtectDataset(trainset, t, args)
    trainloader = DataLoader(
        trainset, args.batch_size, shuffle=True, num_workers=8)
    testloader = DataLoader(
        testset, args.batch_size, shuffle=False, num_workers=8)
    return trainloader, testloader, trainset, testset