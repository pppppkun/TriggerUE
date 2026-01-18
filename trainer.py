from toolbox import AverageMeter, accuracy
from tqdm import tqdm
from torch import nn 
import torch.nn.functional as F
import torch
import wandb


class SLTrainer():
    def __init__(self, criterion, dataloader, args) -> None:
        self.criterion = criterion
        self.dataloader = dataloader
        self.args = args

    def _reset_stats(self):
        self.loss_meters = AverageMeter()
        self.acc_meters = AverageMeter()


    def train(self, epoch, model, optimizer):
        self._reset_stats()
        model.train()
        device = next(model.parameters()).device
        for i, (images, labels) in enumerate(self.dataloader):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = self.criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            acc = accuracy(logits, labels, topk=(1, ))
            self.loss_meters.update(loss.item(), labels.shape[0])
            self.acc_meters.update(acc[0], labels.shape[0])
        payload = {
            'train/acc': self.acc_meters.avg,
            'train/loss': self.loss_meters.avg,
        }
        return payload
    

class LinfPGDAttack(object):
    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.eps = 8/255
        self.k = 10
        self.alpha = 2/255

    def perturb(self, x_natural, y):
        x = x_natural.detach()
        x = x + torch.zeros_like(x).uniform_(-self.eps, self.eps)
        for i in range(self.k):
            x.requires_grad_()
            with torch.enable_grad():
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, [x])[0]
            x = x.detach() + self.alpha * torch.sign(grad.detach())
            x = torch.min(torch.max(x, x_natural - self.eps), x_natural + self.eps)
            x = torch.clamp(x, 0, 1)
        return x


class ATSLTrainer():
    def __init__(self, criterion, dataloader, model, args) -> None:
        self.criterion = criterion
        self.dataloader = dataloader
        self.args = args
        self.adversary = LinfPGDAttack(args, model)

    def _reset_stats(self):
        self.loss_meters = AverageMeter()
        self.acc_meters = AverageMeter()


    def train(self, epoch, model, optimizer):
        self._reset_stats()
        model.train()
        device = next(model.parameters()).device
        for i, (images, labels) in enumerate(self.dataloader):
            images, labels = images.to(device), labels.to(device)
            adv = self.adversary.perturb(images, labels)
            logits = model(adv)
            loss = self.criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            acc = accuracy(logits, labels, topk=(1, ))
            self.loss_meters.update(loss.item(), labels.shape[0])
            self.acc_meters.update(acc[0], labels.shape[0])
        payload = {
            'train/acc': self.acc_meters.avg,
            'train/loss': self.loss_meters.avg,
        }
        return payload