#!/usr/bin/env python
import argparse
import math
import os
import random
import shutil
import time
import warnings
import json
from pprint import pprint
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.models as models

import loader
import builder
from sklearn.metrics.pairwise import cosine_similarity

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='Training')
parser.add_argument('--data-A', metavar='DIR Domain A', help='path to domain A dataset')
parser.add_argument('--data-B', metavar='DIR Domain B', help='path to domain B dataset')
parser.add_argument('-a', '--arch', metavar='ARCH', default='CLIP_RN50x4')
parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=200, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256)')
parser.add_argument('--lr', '--learning-rate', default=0.03, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--schedule', default=[120, 160], nargs='*', type=int,
                    help='learning rate schedule (when to drop lr by 2x)')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum of SGD solver')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')
parser.add_argument('--low-dim', default=128, type=int,
                    help='feature dimension (default: 128)')
parser.add_argument('--moco-m', default=0.999, type=float,
                    help='moco momentum of updating key encoder (default: 0.999)')
parser.add_argument('--temperature', default=0.2, type=float,
                    help='softmax temperature')
parser.add_argument('--mlp', action='store_true',
                    help='use mlp head')
parser.add_argument('--aug-plus', action='store_true',
                    help='use moco-v2/SimCLR data augmentation')
parser.add_argument('--cos', action='store_true',
                    help='use cosine lr schedule')
parser.add_argument('--exp-dir', default='experiment', type=str,
                    help='the directory of the experiment')
parser.add_argument('--ckpt-save', default=20, type=int,
                    help='the frequency of saving ckpt')
parser.add_argument('--instcon-weight', default=1.0, type=float,
                    help='the weight for instance contrastive loss after warm up')
parser.add_argument('--cwcon-weight', default=1.0, type=float,
                    help='the weight for cluster-wise contrastive loss')
parser.add_argument('--cd-cwcon-weight', default=1.0, type=float,
                    help='the weight for cross-domain cluster-wise contrastive loss')
parser.add_argument('--prec-nums', default='1,5,15', type=str,
                    help='the evaluation metric')
parser.add_argument('--pseudo-weight', default=1.0, type=float,
                    help='the weight of pseudo label kl loss')
parser.add_argument('--refinelabel', action='store_true',
                    help='Update pseudo labels after every epoch')
parser.add_argument('--refine-steps', default=100, type=int,
                    help='Number of steps to refine per epoch')
parser.add_argument('--refine-w1', default=10, type=float,
                    help='Weight 1 of normal dist. for refinelabel')
parser.add_argument('--refine-w2', default=15, type=float,
                    help='Weight 2 of normal dist. for refinelabel')
parser.add_argument('--freezexln', action='store_true',
                    help='Freeze all layers except LayerNorms')
parser.add_argument('--prompt', action='store_true',
                    help='Use prompt engineering in training')
parser.add_argument('--n-prompts', default=3, type=int,
                    help='Prompt dimensions')
parser.add_argument('--prompt-dim', default=768, type=int,
                    help='Prompt dimensions')
parser.add_argument('--mappingfn', action='store_true',
                    help='Include x-domain mapping function')
parser.add_argument('--freezemap', action='store_true',
                    help='Freezes mapping function during training')


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if not os.path.exists(args.exp_dir):
        os.makedirs(args.exp_dir)
    
    if not os.path.exists(os.path.join(args.exp_dir, 'checkpoints')):
        os.mkdir(os.path.join(args.exp_dir, 'checkpoints'))

    pprint(args.__dict__)
    with open(os.path.join(args.exp_dir, 'arguments.txt'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)
        
    main_worker(args.gpu, args)


def main_worker(gpu, args):
    
    args.gpu = gpu
    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    print("=> creating model '{}'".format(args.arch))

    cudnn.benchmark = True

    traindirA = os.path.join(args.data_A, 'train')
    traindirB = os.path.join(args.data_B, 'train')
    evaldirA = os.path.join(args.data_A, 'test')
    evaldirB = os.path.join(args.data_B, 'test')
    
    A, _ = loader.folder_content_getter(traindirA)
    B, _ = loader.folder_content_getter(traindirB)
    
    if args.mappingfn:
        mapkey = f'{os.path.basename(args.data_A)}->{os.path.basename(args.data_B)}'
    else:
        mapkey = None
    
    model = builder.UCDIR(
        args.arch,
        dim=args.low_dim, K_A=len(A), K_B=len(B),
        m=args.moco_m, T=args.temperature, mlp=args.mlp,
        freezexln=args.freezexln, mapkey=mapkey, freezemap=args.freezemap,
        prompt=args.prompt, n_prompts=args.n_prompts, prompt_dim=args.prompt_dim)

    n_pix = model.encoder_k.input_resolution    
    train_dataset = loader.TrainDataset(traindirA, traindirB, n_pix=n_pix, aug_plus=args.aug_plus)
    eval_dataset = loader.EvalDataset(traindirA, traindirB, n_pix=n_pix)
    zs_dataset = loader.EvalDataset(evaldirA, evaldirB, n_pix=n_pix)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, sampler=None, drop_last=True)

    eval_loader = torch.utils.data.DataLoader(
        eval_dataset, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.workers, pin_memory=True, sampler=None)
    zs_loader = torch.utils.data.DataLoader(
        zs_dataset, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.workers, pin_memory=True, sampler=None)
    

    torch.cuda.set_device(args.gpu)
    model = model.cuda(args.gpu)

    criterion = nn.CrossEntropyLoss().cuda(args.gpu)

    optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)

    info_save_file = os.path.join(args.exp_dir, 'info.txt')

    for epoch in range(args.epochs):

        info_save = open(info_save_file, 'a')

        if epoch == 0:
            features_A, features_B, targets_A, targets_B, prefeatures_A, prefeatures_B = compute_features(eval_loader, model, args, incl=True)

            features_A = features_A.numpy()
            targets_A = targets_A.numpy()
            prefeatures_A = prefeatures_A.numpy()
            
            features_B = features_B.numpy()
            targets_B = targets_B.numpy()
            prefeatures_B = prefeatures_B.numpy()
        
            model.queue_A.data = torch.tensor(features_A).T.cuda()
            model.queue_B.data = torch.tensor(features_B).T.cuda()
            
            # Initialize pseudo labels
            latent_A, latent_B = model.get_pseudo_latent(prefeatures_A, prefeatures_B)
            prob_A, prob_B = latent_A.softmax(dim=1), latent_B.softmax(dim=1)
            model.register_buffer("latent_A", latent_A)
            model.register_buffer("latent_B", latent_B)
            model.register_buffer("pseudoID_A", prob_A.argmax(dim=-1))
            model.register_buffer("pseudoID_B", prob_B.argmax(dim=-1))
            assert (model.latent_A.requires_grad is False) and (model.latent_B.requires_grad is False)

        adjust_learning_rate(optimizer, epoch, args)

        train(train_loader, model, criterion, optimizer, epoch, args, info_save)

        features_A, features_B, targets_A, targets_B, prefeatures_A, prefeatures_B = compute_features(eval_loader, model, args, incl=True)

        features_A = features_A.numpy()
        targets_A = targets_A.numpy()
        prefeatures_A = prefeatures_A.numpy()
        
        features_B = features_B.numpy()
        targets_B = targets_B.numpy()
        prefeatures_B = prefeatures_B.numpy()

        latent_A, latent_B = model.get_pseudo_latent(prefeatures_A, prefeatures_B)
        prob_A, prob_B = latent_A.softmax(dim=1), latent_B.softmax(dim=1)

        if args.refinelabel:
            for _ in range(args.refine_steps):
                model.refine_labels(latent_A, latent_B, args)
                
        # Zero shot eval
        features_A, features_B, targets_A, targets_B, = compute_features(zs_loader, model, args, incl=False)
        features_A = features_A.numpy()
        targets_A = targets_A.numpy()
        features_B = features_B.numpy()
        targets_B = targets_B.numpy()
        prec_nums = args.prec_nums.split(',')
        zs_res_A, zs_res_B = retrieval_precision_cal(features_A, targets_A, features_B, targets_B,
                                                     preck=(int(prec_nums[0]), int(prec_nums[1]), int(prec_nums[2])))

        print(f'Epoch: {epoch}/{args.epochs} \n')
        print(f'---------------------------- \n')
        print("Zero-shot Domain A->B: P@{}: {}; P@{}: {}; P@{}: {} \n".format(int(prec_nums[0]), zs_res_A[0],
                                                                              int(prec_nums[1]), zs_res_A[1],
                                                                              int(prec_nums[2]), zs_res_A[2]))
        print("Zero-shot Domain B->A: P@{}: {}; P@{}: {}; P@{}: {} \n".format(int(prec_nums[0]), zs_res_B[0],
                                                                              int(prec_nums[1]), zs_res_B[1],
                                                                              int(prec_nums[2]), zs_res_B[2]))
            
        if (epoch+1) % args.ckpt_save == 0:
            save_checkpoint(model.state_dict(), False,
                            os.path.join(args.exp_dir, 'checkpoints', f'checkpoint_{epoch:03}.pth.tar'))
        
        
        info_save.close()

def train(train_loader, model, criterion, optimizer, epoch, args, info_save):

    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')

    losses = {'Inst_A': AverageMeter('Inst_Loss_A', ':.4e'),
              'Inst_B': AverageMeter('Inst_Loss_B', ':.4e'),
              'Cwcon_A': AverageMeter('Cwcon_Loss_A', ':.4e'),
              'Cwcon_B': AverageMeter('Cwcon_Loss_B', ':.4e'),
              'PseudoKL_A': AverageMeter('PseudoKL_Loss_A', ':.4e'),
              'PseudoKL_B': AverageMeter('PseudoKL_Loss_B', ':.4e'),
              'CD_Cwcon_A': AverageMeter('CD_Cwcon_Loss_A', ':.4e'),
              'CD_Cwcon_B': AverageMeter('CD_Cwcon_Loss_B', ':.4e'),
              'Total_loss': AverageMeter('Loss_Total', ':.4e')}

    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time,
         losses['Total_loss'],
         losses['Inst_A'], losses['Inst_B'],
         losses['Cwcon_A'], losses['Cwcon_B'],
         losses['CD_Cwcon_A'], losses['CD_Cwcon_B'],
         losses['PseudoKL_A'], losses['PseudoKL_B']],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    for i, (images_A, image_ids_A, images_B, image_ids_B, cates_A, cates_B) in enumerate(train_loader):

        data_time.update(time.time() - end)

        if args.gpu is not None:
            images_A[0] = images_A[0].cuda(args.gpu, non_blocking=True)
            images_A[1] = images_A[1].cuda(args.gpu, non_blocking=True)
            image_ids_A = image_ids_A.cuda(args.gpu, non_blocking=True)

            images_B[0] = images_B[0].cuda(args.gpu, non_blocking=True)
            images_B[1] = images_B[1].cuda(args.gpu, non_blocking=True)
            image_ids_B = image_ids_B.cuda(args.gpu, non_blocking=True)

        losses_instcon, \
        losses_pseudokl, \
        q_A,  q_B, \
        losses_cd_cwcon, \
        losses_cwcon = model(im_q_A=images_A[0], im_k_A=images_A[1],
                             im_id_A=image_ids_A, im_q_B=images_B[0],
                             im_k_B=images_B[1], im_id_B=image_ids_B,
                             criterion=criterion)

        inst_loss_A = losses_instcon['domain_A']
        inst_loss_B = losses_instcon['domain_B']
        
        losses['Inst_A'].update(inst_loss_A.item(), images_A[0].size(0))
        losses['Inst_B'].update(inst_loss_B.item(), images_B[0].size(0))

        loss_A = inst_loss_A * args.instcon_weight
        loss_B = inst_loss_B * args.instcon_weight

        # Zero-shot KL loss
        pseudokl_loss_A = losses_pseudokl['domain_A']
        pseudokl_loss_B = losses_pseudokl['domain_B']
        losses['PseudoKL_A'].update(pseudokl_loss_A.item(), images_A[0].size(0))
        losses['PseudoKL_B'].update(pseudokl_loss_B.item(), images_B[0].size(0))
        loss_A += pseudokl_loss_A * args.pseudo_weight
        loss_B += pseudokl_loss_B * args.pseudo_weight

        # Cluster-wise contrastive loss
        cwcon_loss_A = losses_cwcon['domain_A']
        cwcon_loss_B = losses_cwcon['domain_B']

        losses['Cwcon_A'].update(cwcon_loss_A.item(), images_A[0].size(0))
        losses['Cwcon_B'].update(cwcon_loss_B.item(), images_B[0].size(0))
        
        loss_A += cwcon_loss_A * args.cwcon_weight
        loss_B += cwcon_loss_B * args.cwcon_weight

        # Cross-domain cluster-wise constrastive loss
        cd_cwcon_loss_A = losses_cd_cwcon['domain_A']
        cd_cwcon_loss_B = losses_cd_cwcon['domain_B']

        losses['CD_Cwcon_A'].update(cd_cwcon_loss_A.item(), images_A[0].size(0))
        losses['CD_Cwcon_B'].update(cd_cwcon_loss_B.item(), images_B[0].size(0))

        loss_A += cd_cwcon_loss_A * args.cd_cwcon_weight
        loss_B += cd_cwcon_loss_B * args.cd_cwcon_weight

        all_loss = (loss_A + loss_B) / 2

        losses['Total_loss'].update(all_loss.item(), images_A[0].size(0))

        optimizer.zero_grad()
        all_loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            info = progress.display(i)
            info_save.write(info + '\n')


def compute_features(eval_loader, model, args, incl=False):
    print('Computing features...')
    model.eval()

    features_A = torch.zeros(eval_loader.dataset.domainA_size, args.low_dim).cuda()
    features_B = torch.zeros(eval_loader.dataset.domainB_size, args.low_dim).cuda()

    if incl:
        prefeatures_A = torch.zeros(eval_loader.dataset.domainA_size, model.encoder_q.output_dim).cuda()
        prefeatures_B = torch.zeros(eval_loader.dataset.domainB_size, model.encoder_q.output_dim).cuda()

    targets_all_A = torch.zeros(eval_loader.dataset.domainA_size, dtype=torch.int64).cuda()
    targets_all_B = torch.zeros(eval_loader.dataset.domainB_size, dtype=torch.int64).cuda()

    for i, (images_A, indices_A, targets_A, images_B, indices_B, targets_B) in enumerate(tqdm(eval_loader)):
        with torch.no_grad():
            images_A = images_A.cuda(non_blocking=True)
            images_B = images_B.cuda(non_blocking=True)

            targets_A = targets_A.cuda(non_blocking=True)
            targets_B = targets_B.cuda(non_blocking=True)

            feats_A, feats_B, prefeat_A, prefeat_B = model(im_q_A=images_A, im_q_B=images_B, is_eval=True)

            features_A[indices_A] = feats_A
            features_B[indices_B] = feats_B

            if incl:
                prefeatures_A[indices_A] = prefeat_A
                prefeatures_B[indices_B] = prefeat_B

            targets_all_A[indices_A] = targets_A
            targets_all_B[indices_B] = targets_B

    if incl:
        return features_A.cpu(), features_B.cpu(), targets_all_A.cpu(), targets_all_B.cpu(), prefeatures_A.cpu(), prefeatures_B.cpu()
    else:
        return features_A.cpu(), features_B.cpu(), targets_all_A.cpu(), targets_all_B.cpu()


def retrieval_precision_cal(features_A, targets_A, features_B, targets_B, preck=(1, 5, 15)):

    dists = cosine_similarity(features_A, features_B)
    del features_A, features_B

    res_A = []
    res_B = []
    for domain_id in ['A', 'B']:
        if domain_id == 'A':
            query_targets = targets_A
            gallery_targets = targets_B

            all_dists = dists

            res = res_A
        else:
            query_targets = targets_B
            gallery_targets = targets_A

            all_dists = dists.transpose()
            res = res_B

        sorted_indices = np.argsort(-all_dists, axis=1)
        sorted_cates = gallery_targets[sorted_indices.flatten()].reshape(sorted_indices.shape)
        del sorted_indices
        correct = (sorted_cates == np.tile(query_targets[:, np.newaxis], sorted_cates.shape[1]))
        del sorted_cates

        for k in preck:
            total_num = 0
            positive_num = 0
            for index in range(all_dists.shape[0]):

                temp_total = min(k, (gallery_targets == query_targets[index]).sum())
                pred = correct[index, :temp_total]

                total_num += temp_total
                positive_num += pred.sum()
            res.append(positive_num / total_num * 100.0)

    return res_A, res_B


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        return ' '.join(entries)

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate based on schedule"""
    lr = args.lr
    if args.cos:  # cosine lr schedule
        lr *= 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
    else:  # stepwise lr schedule
        for milestone in args.schedule:
            lr *= 0.5 if epoch >= milestone else 1.
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()
