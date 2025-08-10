import torch
import torch.nn as nn
from functools import partial
from collections import OrderedDict
from torch.nn import functional as F
import os
import math
import clip
import numpy as np
from clip.model import AttentionPool2d

class UCDIR(nn.Module):

    def __init__(self, base_encoder, dim=128, K_A=65536, K_B=65536,
                 m=0.999, T=0.1, mlp=False,
                 freezexln=False, mapkey=None, freezemap=False,
                 prompt=False, n_prompts=3, prompt_dim=768):

        super(UCDIR, self).__init__()

        self.K_A = K_A
        self.K_B = K_B
        self.m = m
        self.T = T
        
        norm_layer = partial(SplitBatchNorm, num_splits=2)

        if prompt:
            self.prompt = nn.Parameter(torch.randn(n_prompts, prompt_dim))
        else:
            self.prompt = None

        # num_classes (or dim) is now fixed by clip arch
        if mlp:
            mlp = dim
        self.encoder_q = load_clip(base_encoder, mlp=mlp, mapkey=mapkey) 
        self.encoder_k = load_clip(base_encoder, mlp=mlp, mapkey=mapkey, norm_layer=norm_layer) 

        if freezexln:
            self.encoder_q.apply(freeze_all_but_ln)
            # Unfreeze the final mlp head
            if isinstance(self.encoder_q.mlp, nn.Linear):
                self.encoder_q.mlp.weight.requires_grad = True
                self.encoder_q.mlp.bias.requires_grad = True
        
        if (mapkey is not None):
            if freezemap:
                self.encoder_q.mappingfn.weight.requires_grad = False
            else: 
                self.encoder_q.mappingfn.weight.requires_grad = True

        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data) 
            param_k.requires_grad = False 

        # Preload text embeddings
        self.register_buffer('text_embeds',
            torch.load('models/CLIP_80class_embeds.pth.tar')[base_encoder.split('_')[-1]].float() 
        )

        # create the queues
        self.register_buffer("queue_A", torch.randn(dim, K_A))
        self.queue_A = F.normalize(self.queue_A, dim=0)
        self.register_buffer("queue_A_ptr", torch.zeros(1, dtype=torch.long))

        self.register_buffer("queue_B", torch.randn(dim, K_B))
        self.queue_B = F.normalize(self.queue_B, dim=0)
        self.register_buffer("queue_B_ptr", torch.zeros(1, dtype=torch.long))

        self.kl_loss = nn.KLDivLoss(reduction='batchmean', log_target=True)


    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue_singlegpu(self, keys, key_ids, domain_id):
        if domain_id == 'A':
            self.queue_A.index_copy_(1, key_ids, keys.T)
        elif domain_id == 'B':
            self.queue_B.index_copy_(1, key_ids, keys.T)

    @torch.no_grad()
    def _batch_shuffle_singlegpu(self, x):

        idx_shuffle = torch.randperm(x.shape[0]).cuda()

        idx_unshuffle = torch.argsort(idx_shuffle)

        return x[idx_shuffle], idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle_singlegpu(self, x, idx_unshuffle):

        return x[idx_unshuffle]

    def forward(self, im_q_A, im_q_B, im_k_A=None, im_id_A=None,
                im_k_B=None, im_id_B=None, is_eval=False,
                criterion=None):

        im_q = torch.cat([im_q_A, im_q_B], dim=0)

        if is_eval:
            k, z = self.encoder_k(im_q, self.prompt if self.prompt is not None else None)
            k = F.normalize(k, dim=1)
            z = F.normalize(z, dim=1)

            k_A, k_B = torch.split(k, im_q_A.shape[0])
            z_A, z_B = torch.split(z, im_q_A.shape[0])
            return k_A, k_B, z_A, z_B

        q, z = self.encoder_q(im_q, self.prompt if self.prompt is not None else None)
        q = F.normalize(q, dim=1)
        z = F.normalize(z, dim=1)
        
        q_A, q_B = torch.split(q, im_q_A.shape[0])
        z_A, z_B = torch.split(z, im_q_A.shape[0])

        im_k = torch.cat([im_k_A, im_k_B], dim=0)

        with torch.no_grad():
            self._momentum_update_key_encoder()

            im_k, idx_unshuffle = self._batch_shuffle_singlegpu(im_k)

            k, _ = self.encoder_k(im_k)
            k = F.normalize(k, dim=1)

            k = self._batch_unshuffle_singlegpu(k, idx_unshuffle)

            k_A, k_B = torch.split(k, im_k_A.shape[0])

        self._dequeue_and_enqueue_singlegpu(k_A, im_id_A, 'A')
        self._dequeue_and_enqueue_singlegpu(k_B, im_id_B, 'B')

        loss_instcon_A, \
        loss_instcon_B = self.instance_contrastive_loss(q_A, k_A, im_id_A,
                                                        q_B, k_B, im_id_B,
                                                        criterion)

        losses_instcon = {'domain_A': loss_instcon_A,
                          'domain_B': loss_instcon_B}

        losses_pseudokl = self.pseudo_kl_loss(z_A, im_id_A, 
                                              z_B, im_id_B)

        losses_cwcon = self.cluster_contrastive_loss(q_A, k_A, im_id_A,
                                                     q_B, k_B, im_id_B,
                                                     )
        
        losses_cd_cwcon = self.cross_domain_cluster_contrastive_loss(q_A, k_A, im_id_A,
                                                                    q_B, k_B, im_id_B,
                                                                    )

        return losses_instcon, losses_pseudokl, q_A, q_B, losses_cd_cwcon, losses_cwcon

    def get_pseudo_latent(self, feat_A, feat_B):
        if type(feat_A) == np.ndarray: feat_A = torch.Tensor(feat_A).cuda()
        if type(feat_B) == np.ndarray: feat_B = torch.Tensor(feat_B).cuda()
        # text_embed_norm = F.normalize(self.text_embeds, p=2, dim=1) # [80, 640]
        text_embed_norm = self.text_embeds
        latent_A = torch.sigmoid(torch.matmul(feat_A, text_embed_norm.t())) # [N, 80]
        latent_B = torch.sigmoid(torch.matmul(feat_B, text_embed_norm.t())) # [N, 80]
        return latent_A, latent_B

    def refine_labels(self, probs_A, probs_B, args):
        
        def gauss(x, w=args.refine_w1, mu=0.5, sigma=1/math.sqrt(args.refine_w2*math.pi)):
            return (w * sigma/math.sqrt(2*math.pi)) * torch.exp(-(x - mu)**2 / (2 * sigma**2))

        self.latent_A.requires_grad = True # [N, 80]
        self.latent_B.requires_grad = True

        loss_A = self.kl_loss(self.latent_A.softmax(dim=1).log(), probs_A.softmax(dim=1).log())
        loss_B = self.kl_loss(self.latent_B.softmax(dim=1).log(), probs_B.softmax(dim=1).log())
        
        weight_A = gauss(self.latent_A.detach())
        weight_B = gauss(self.latent_B.detach())
        
        loss_A.backward()
        loss_B.backward()
        with torch.no_grad():
            self.latent_A.copy_(self.latent_A - weight_A * self.latent_A.grad) 
            self.latent_B.copy_(self.latent_B - weight_B * self.latent_B.grad)
            self.latent_A.grad.zero_()
            self.latent_B.grad.zero_()
        
            self.latent_A.requires_grad = False
            self.latent_B.requires_grad = False
            
            self.pseudoID_A.copy_(self.latent_A.softmax(dim=1).argmax(dim=-1))
            self.pseudoID_B.copy_(self.latent_B.softmax(dim=1).argmax(dim=-1))

    def pseudo_kl_loss(self,
                       z_A, im_id_A, 
                       z_B, im_id_B,
                       ):
        probs_A, probs_B = self.get_pseudo_latent(z_A, z_B) 
        tgt_A, tgt_B = self.latent_A[im_id_A], self.latent_B[im_id_B] 
        
        loss_A = self.kl_loss(probs_A.softmax(dim=1).log(), tgt_A.softmax(dim=1).log())
        loss_B = self.kl_loss(probs_B.softmax(dim=1).log(), tgt_B.softmax(dim=1).log())
        return {'domain_A': loss_A, 'domain_B': loss_B}
    
    def instance_contrastive_loss(self,
                                  q_A, k_A, im_id_A,
                                  q_B, k_B, im_id_B,
                                  criterion):

        l_pos_A = torch.einsum('nc,nc->n', [q_A, k_A]).unsqueeze(-1)
        l_pos_B = torch.einsum('nc,nc->n', [q_B, k_B]).unsqueeze(-1)

        l_all_A = torch.matmul(q_A, self.queue_A.clone().detach())
        l_all_B = torch.matmul(q_B, self.queue_B.clone().detach())

        mask_A = torch.arange(self.queue_A.shape[1]).cuda() != im_id_A[:, None]
        l_neg_A = torch.masked_select(l_all_A, mask_A).reshape(q_A.shape[0], -1)

        mask_B = torch.arange(self.queue_B.shape[1]).cuda() != im_id_B[:, None]
        l_neg_B = torch.masked_select(l_all_B, mask_B).reshape(q_B.shape[0], -1)

        logits_A = torch.cat([l_pos_A, l_neg_A], dim=1)
        logits_B = torch.cat([l_pos_B, l_neg_B], dim=1)

        logits_A /= self.T
        logits_B /= self.T

        labels_A = torch.zeros(logits_A.shape[0], dtype=torch.long).cuda()
        labels_B = torch.zeros(logits_B.shape[0], dtype=torch.long).cuda()

        loss_A = criterion(logits_A, labels_A)
        loss_B = criterion(logits_B, labels_B)

        return loss_A, loss_B


    def contrast_loss(self, q_feat, k_feat, cor_pseudo_id, pseudoID, queue):
                          
        mask = torch.eq(cor_pseudo_id.contiguous().view(-1, 1),
                        pseudoID.contiguous().view(1, -1)).float() 

        all_score = torch.div(torch.matmul(q_feat, queue), self.T) 
        exp_all_score = torch.exp(all_score) 
        log_prob = all_score - torch.log(exp_all_score.sum(1, keepdim=True)) 
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8) 
        loss = -mean_log_prob_pos.mean()
        return loss


    def cluster_contrastive_loss(self, q_A, k_A, im_id_A, q_B, k_B, im_id_B):
        all_losses = {'domain_A': [], 'domain_B': []}

        for domain_id in ['A', 'B']:
            if domain_id == 'A':
                loss = self.contrast_loss(q_feat = q_A,
                                          k_feat = k_A,
                                          cor_pseudo_id = self.pseudoID_A[im_id_A],
                                          pseudoID = self.pseudoID_A,
                                          queue = self.queue_A.clone().detach()
                )
            else:
                loss = self.contrast_loss(q_feat = q_B,
                                          k_feat = k_B,
                                          cor_pseudo_id = self.pseudoID_B[im_id_B],
                                          pseudoID = self.pseudoID_B,
                                          queue = self.queue_B.clone().detach()
                )
            
            all_losses['domain_' + domain_id] = loss
        
        return all_losses

    def cross_domain_cluster_contrastive_loss(self, q_A, k_A, im_id_A, q_B, k_B, im_id_B):
        all_losses = {'domain_A': [], 'domain_B': []}

        for domain_id in ['A', 'B']:
            if domain_id == 'A':
                loss = self.contrast_loss(q_feat = q_A,
                                          k_feat = k_A,
                                          cor_pseudo_id = self.pseudoID_A[im_id_A],
                                          pseudoID = self.pseudoID_B,
                                          queue = self.queue_B.clone().detach()
                )
            else:
                loss = self.contrast_loss(q_feat = q_B,
                                          k_feat = k_B,
                                          cor_pseudo_id = self.pseudoID_B[im_id_B],
                                          pseudoID = self.pseudoID_A,
                                          queue = self.queue_A.clone().detach()
                )
            
            all_losses['domain_' + domain_id] = loss
        
        return all_losses

def freeze_all_but_ln(m):
    if not isinstance(m, nn.LayerNorm):
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.requires_grad_(False)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.requires_grad_(False)

# SplitBatchNorm: simulate multi-gpu behavior of BatchNorm in one gpu by splitting alone the batch dimension
# implementation adapted from https://github.com/davidcpage/cifar10-fast/blob/master/torch_backend.py
class SplitBatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, num_splits, **kw):
        super().__init__(num_features, **kw)
        self.num_splits = num_splits

    def forward(self, input):
        N, C, H, W = input.shape

        if self.training or not self.track_running_stats:
            running_mean_split = self.running_mean.repeat(self.num_splits)
            running_var_split = self.running_var.repeat(self.num_splits)

            outcome = F.batch_norm(
                input.view(-1, C * self.num_splits, H, W), running_mean_split, running_var_split,
                self.weight.repeat(self.num_splits), self.bias.repeat(self.num_splits),
                True, self.momentum, self.eps).view(N, C, H, W)
            self.running_mean.data.copy_(running_mean_split.view(self.num_splits, C).mean(dim=0))
            self.running_var.data.copy_(running_var_split.view(self.num_splits, C).mean(dim=0))
            return outcome
        else:
            return F.batch_norm(
                input, self.running_mean, self.running_var,
                self.weight, self.bias, False, self.momentum, self.eps)

def load_clip(name, mlp=False, mapkey=None, norm_layer=None):
    """
    Only resnet models implemented for now
    """
    from clip.clip import _download, available_models
    _MODELS = {
        "RN50": "https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt",
        "RN101": "https://openaipublic.azureedge.net/clip/models/8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599/RN101.pt",
        "RN50x4": "https://openaipublic.azureedge.net/clip/models/7e526bd135e493cef0776de27d5f42653e6b4c8bf9e0f653bb11773263205fdd/RN50x4.pt",
        "RN50x16": "https://openaipublic.azureedge.net/clip/models/52378b407f34354e150460fe41077663dd5b39c54cd0bfd2b27167a4a06ec9aa/RN50x16.pt",
        "RN50x64": "https://openaipublic.azureedge.net/clip/models/be1cfb55d75a9666199fb2206c106743da0f6468c9d327f3e0d0a543a9919d9c/RN50x64.pt",
        "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
        "ViT-B/16": "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
        "ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
        "ViT-L/14@336px": "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
    }
    
    name = name.split('_')[-1]
    
    vit = 'ViT' in name
    if name in _MODELS:
        model_path = _download(_MODELS[name], os.path.expanduser("~/.cache/clip"))
    elif os.path.isfile(name):
        model_path = name
    else:
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    with open(model_path, 'rb') as opened_file:
        try:
            # loading JIT archive
            model = torch.jit.load(opened_file, map_location="cpu")
            state_dict = model.state_dict()
        except RuntimeError:
            # loading saved state dict
            state_dict = torch.load(opened_file, map_location="cpu")
    
    # Get params from state_dict
    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
        vision_heads = vision_width // 64
        embed_dim = state_dict["text_projection"].shape[1]
        
        if mapkey is not None:
            mapkey = f'{name},{mapkey}'
        
        model = CLIPVisionTransformer(input_resolution=image_resolution,
                                      patch_size=vision_patch_size,
                                      width=vision_width,
                                      layers=vision_layers,
                                      heads=vision_heads,
                                      output_dim=embed_dim,
                                      mlp=mlp,
                                      mapkey=mapkey
                                      )
        
    else:
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32
        vision_heads = vision_width * 32 // 64
        embed_dim = state_dict["text_projection"].shape[1]
    
        if mapkey is not None:
            mapkey = f'{name},{mapkey}'
    
        model = CLIPVisionResnet(
                    layers=vision_layers,
                    output_dim=embed_dim,
                    heads=vision_heads,
                    input_resolution=image_resolution,
                    width=vision_width,
                    norm_layer=norm_layer,
                    mlp=mlp,
                    mapkey=mapkey
                )
    
    # Load pretrained weights (Works for SplitBatchNorm as well: same weights as BatchNorm2D)
    current_state = model.state_dict()
    used_pretrained_state = {}
    for k in current_state:
        if 'visual.'+ k in state_dict:
            used_pretrained_state[k] = state_dict['visual.'+ k]
    current_state.update(used_pretrained_state)
    model.load_state_dict(current_state)
    
    return model

class CLIPVisionTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int,
                 mlp=False, mapkey=None):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
        if mlp:
            self.mlp = nn.Linear(output_dim, mlp)
        else:
            self.mlp = nn.Identity()
        
        self.map = False
        if mapkey is not None:
            self.map = True
            n, m = mapkey.split(',')
            self.mappingfn = nn.Linear(output_dim, output_dim, bias=None)
            w = torch.load('data/domain_mappings.pth.tar')[n][m]
            self.mappingfn.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, prompt: torch.Tensor = None):
        o_dtype = x.dtype
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        if prompt is not None:
            # prompt should be of shape [*, N, width]
            prompt = prompt.expand(x.shape[0], -1, -1)
            x = torch.cat([x, prompt], dim=1) # [*, grid ** 2 + 1 + N, width]
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x[:, 0, :])

        if self.proj is not None:
            x = x @ self.proj

        if self.map:
            x_A, x_B = torch.split(x, x.shape[0]//2)
            x = torch.cat([x_A, self.mappingfn(x_B)], dim=0)

        out = self.mlp(x)

        return out.type(o_dtype), x.type(o_dtype)

class CLIPVisionResnet(nn.Module):
    """
    Modified version of CLIP's vision resnet to replace BN layers if needed
    """
    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64, norm_layer=None,
                 mlp=False, mapkey=None):
        super().__init__()
        
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = norm_layer(width // 2)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = norm_layer(width // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = norm_layer(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0], norm_layer=norm_layer)
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2, norm_layer=norm_layer)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2, norm_layer=norm_layer)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2, norm_layer=norm_layer)

        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(input_resolution // 32, embed_dim, heads, output_dim)
        if mlp:
            self.mlp = nn.Linear(output_dim, mlp)
        else:
            self.mlp = nn.Identity()
            
        self.map = False
        if mapkey is not None:
            self.map = True
            n, m = mapkey.split(',')
            self.mappingfn = nn.Linear(output_dim, output_dim, bias=None)
            w = torch.load('data/domain_mappings.pth.tar')[n][m]
            self.mappingfn.weight = nn.Parameter(w)

    def _make_layer(self, planes, blocks, stride=1, norm_layer=nn.BatchNorm2d):
        layers = [Bottleneck(self._inplanes, planes, stride, norm_layer=norm_layer)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes, norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, x, _=None):
        def stem(x):
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.relu3(self.bn3(self.conv3(x)))
            x = self.avgpool(x)
            return x

        o_dtype = x.dtype
        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attnpool(x)

        if self.map:
            x_A, x_B = torch.split(x, x.shape[0]//2)
            x = torch.cat([x_A, self.mappingfn(x_B)], dim=0)

        out = self.mlp(x)

        return out.type(o_dtype), x.type(o_dtype)
    
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, norm_layer=nn.BatchNorm2d):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = norm_layer(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = norm_layer(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", norm_layer(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu3(out)
        return out
    
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)

class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)