from toolbox import AverageMeter, accuracy
from tqdm import tqdm
import torch.nn.functional as F
import torch
import wandb


class SLEvaluator():
    def __init__(self, dataloader, args):
        self.criterion = torch.nn.CrossEntropyLoss()
        self.dataloader = dataloader
        self.args = args
        self.current_acc = 0
        self.current_acc_top5 = 0

    def _reset_stats(self):
        self.loss_meters = AverageMeter()
        self.acc_meters = AverageMeter()
        self.predicts = []
        self.labels = []
        # self.confusion_matrix = torch.zeros(
        #     self.args.num_classes, self.args.num_classes)

    def eval(self, epoch, model):
        self._reset_stats()
        model.eval()
        device = next(model.parameters()).device
        for i, (images, labels) in enumerate(self.dataloader):
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                pred = model(images)
                loss = self.criterion(pred, labels)
                acc, acc5 = accuracy(pred, labels, topk=(1, 5))
                _, preds = torch.max(pred, 1)
            # for t, p in zip(labels.view(-1), preds.view(-1)):
                # self.confusion_matrix[t.long(), p.long()] += 1
            self.labels.append(labels.data.cpu().numpy())
            self.predicts.append(preds.data.cpu().numpy())
            self.loss_meters.update(loss.item(), n=images.size(0))
            self.acc_meters.update(acc.item(), n=images.size(0))
        payload = {
            'val/acc': self.acc_meters.avg,
            'val/loss': self.loss_meters.avg,
        }
        return payload
    

    def confusion_matrix(self):
        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        import seaborn as sns  # 用于更美观的热图显示
        self.labels = np.concatenate(self.labels)
        self.predicts = np.concatenate(self.predicts)
        # 示例数据
        # 计算混淆矩阵
        # cm = confusion_matrix(self.labels, self.predicts)
        import wandb
        from constant import cifar10_class_names
        wandb.log({'CM':wandb.sklearn.plot_confusion_matrix(self.labels, self.predicts, cifar10_class_names)})
                   
                #    .confusion_matrix(probs=None,
                                                                # y_true=self.labels, preds=self.predicts,
                                                                # class_names=cifar10_class_names)})
