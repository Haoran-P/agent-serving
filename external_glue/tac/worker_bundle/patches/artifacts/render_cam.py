"""CPU-only, pretrained image classification and class activation maps on workspace inputs."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

weights=Path(__file__).resolve().parent/"vision-deps/resnet18-f37072fd.pth"
args=json.load(sys.stdin)
torch.set_num_threads(2)
model=resnet18()
model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
model.eval()
layers=dict(model.named_modules())
with Image.open(args["image"]) as im:
    if im.width*im.height>24_000_000: raise ValueError("Image exceeds 24M pixels.")
    original=im.convert("RGB")
if "crop" in args:
    box=args["crop"]
    if len(box)!=4 or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1: raise ValueError("Use a normalized rectangular crop.")
    original=original.crop(tuple(round(v*s) for v,s in zip(box,original.size*2)))
frame=transforms.CenterCrop(224)(transforms.Resize(256)(original))
x=transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])(transforms.ToTensor()(frame)).unsqueeze(0)
layer=args.get("layer","layer4.1.conv2")
if layer not in layers or not (isinstance(layers[layer],torch.nn.Conv2d) or layer.startswith("layer")):
    raise ValueError("Select a ResNet convolution or residual block, e.g. layer4.1.conv2 or layer4.1.")
saved=[]
def capture(module,inputs,tensor):
    tensor.retain_grad()
    saved.append(tensor)
hook=layers[layer].register_forward_hook(capture)
try: scores=model(x)[0]
finally: hook.remove()
probs=scores.softmax(0)
values,indices=probs.topk(5)
categories=ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
result={"top_classes":[{"index":int(i),"label":categories[i],"probability":round(float(v.detach()),5)} for i,v in zip(indices,values)]}
if "overlay" in args:
    target=args.get("target_class",int(indices[0]))
    if type(target)!=int or not 0<=target<1000: raise ValueError("Invalid class index")
    scores[target].backward()
    activation=saved[0].detach()
    gradient=saved[0].grad.detach()
    cam=(gradient.mean(dim=(2,3),keepdim=True)*activation).sum(1).clamp_min(0)[0].numpy()
    maximum=float(cam.max())
    if maximum>0: cam/=maximum
    base=original if args.get("frame","original")=="original" else frame
    rgb=np.asarray(base)
    heat=cv2.resize(cam,base.size,interpolation=cv2.INTER_LINEAR)
    color=cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_JET)
    blended=np.float32(cv2.cvtColor(color,cv2.COLOR_BGR2RGB))*args.get("alpha",0.4)+rgb
    blended=np.uint8(255*blended/max(1,float(blended.max())))
    Image.fromarray(blended).save(args["overlay"],format="JPEG")
    torch.save(activation,args["activations"]);torch.save(gradient,args["gradients"])
    result.update(layer=layer,target_class=categories[target],activation_shape=list(activation.shape),
                  cam_grid=np.round(cv2.resize(cam,(7,7),interpolation=cv2.INTER_AREA),3).tolist(),
                  grid_coordinates="Rows run top to bottom and columns left to right on the center-cropped input.")
print(json.dumps(result))

