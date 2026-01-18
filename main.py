import argparse
import torch
from trainer import SLTrainer, ATSLTrainer
from evaluator import SLEvaluator
from tqdm import tqdm
from dataset import create_dataloader, CutMixCrossEntropyLoss
from torch.nn import CrossEntropyLoss
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from toolbox import log, init_wandb, setup_seed
from models.resnet_cifar import resnet18_cifar


def parse_option():
    parser = argparse.ArgumentParser("argument for noise generation")
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--momentum", default=0.9)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--Tmax", default=100)
    parser.add_argument("--epoch", default=100, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--pretrained_noises", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dataset", default='cifar10')
    parser.add_argument("--model", default='resnet18')
    parser.add_argument("--dataroot", default="../datasets")
    parser.add_argument("--savepath", default="ckpt")
    parser.add_argument("--attack", type=str, default='wanet')
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--poison_rate", type=float, default=1)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train_benign", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--wandb', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--num_classes", default=10)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--augmentation", default=None)
    parser.add_argument("--at", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    if args.dataset == 'cifar10':
        args.num_classes = 10
    if args.dataset == 'cifar100':
        args.num_classes = 100
    if args.dataset == 'stl10':
        args.num_classes = 10
    if args.dataset == 'svhn':
        args.num_classes = 10
    if args.dataset == 'tinyimagenet':
        args.num_classes = 200
    if args.dataset == 'imagenet':
        args.num_classes = 100
    return args


def init_model(args):
    if args.train_benign:
        from torchattacks.resnet import resnet18
        return resnet18(num_classes=args.num_classes)
    if args.model == 'resnet18':
        if 'imagenet' in args.dataset or 'stl' in args.dataset:
            from torchvision.models import resnet18
            return resnet18(num_classes=args.num_classes)
        else:
            return resnet18_cifar(num_classes=args.num_classes)
    if args.model == 'vgg19':
        from models.vgg import VGG
        return VGG('VGG19')
    if args.model == 'google':
        from models.googlenet import GoogLeNet
        return GoogLeNet()
    if args.model == 'mobile':
        from models.mobilenet import MobileNet
        return MobileNet()
    if args.model == 'efficient':
        from models.efficientnet import EfficientNetB0
        return EfficientNetB0()
    if args.model == 'dense':
        from models.densenet import densenet_cifar
        return densenet_cifar()
    if args.model == 'vit':
        from vit_pytorch import ViT
        # from models.vit import ViT
        return ViT(
            image_size = 32,
            patch_size = 4,
            num_classes = 10,
            dim = 512,
            depth = 6,
            heads = 8,
            mlp_dim = 512,
            dropout = 0.1,
            emb_dropout = 0.1
        )

def save_model(args, model):
    # pass
    torch.save(model.state_dict(), f'ckpt/badnets_class0_{args.dataset}_rn18.zip')


def init_optimizer(args, model):
    optimizer = SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, args.Tmax)
    return optimizer, scheduler


def main():
    args = parse_option()
    print(args)
    init_wandb(args)
    model = init_model(args).to('cuda:1')
    trainloader, testloader, trainset, testset = create_dataloader(args)
    optimizer, scheduler = init_optimizer(args, model)
    ce = CrossEntropyLoss()
    # ce = CutMixCrossEntropyLoss()
    if args.at:
        trainer = ATSLTrainer(ce, trainloader, model, args)
    else:
        trainer = SLTrainer(ce, trainloader, args)
    evaluator = SLEvaluator(testloader, args)
    for epoch in tqdm(range(args.epoch)):
        payload = {}
        p1 = trainer.train(epoch, model, optimizer)
        p2 = evaluator.eval(epoch, model)
        payload.update(p1)
        payload.update(p2)
        payload['epoch'] = epoch
        log(args, payload)
        scheduler.step()
    # evaluator.confusion_matrix()
    # torch.save(evaluator.labels, 'blend_0_labels.pt')
    # torch.save(evaluator.predicts, 'blend_0_predicts.pt')
    if args.save:
        save_model(args, model)
        # trainset.export()
        # torch.save(trainset.get_noise(), f'ckpt/{args.dataset}_resnet18_clip_noises_steps{args.steps}.pt')
    

if __name__ == '__main__':
    main()