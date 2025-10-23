import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from torchvision.transforms import ToTensor, Lambda, Compose
from torchvision import transforms as T
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image

class BU3DFEDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None, train=True):
        self.img_labels = pd.read_csv(annotations_file, header=None)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform
        self.train = train

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = self.img_labels.iloc[idx, 0]
        if(datatype=='2D'):
            image = Image.open(self.img_dir + img_path)
            image = image.resize((224,224))
        elif(datatype=='Depth'):
            img_path = img_path.replace('2D.bmp','3D.bmp')
            image = Image.open(self.img_dir + img_path).convert('RGB')
        
        label1 = self.img_labels.iloc[idx, 1]
        label2 = self.img_labels.iloc[idx, 2]
        label3 = self.img_labels.iloc[idx, 3]
        label4 = self.img_labels.iloc[idx, 4]
        
        if self.transform:
            transform = []
            if self.train:
                transform.append(T.RandomHorizontalFlip())
            transform.append(T.ToTensor())
            transform.append(T.Normalize([0.5]*3, [0.5]*3))        
            transform = T.Compose(transform)
            image = transform(image)
            
        if self.target_transform:
            label1 = self.target_transform(label1)
            label2 = self.target_transform(label2)
            label3 = self.target_transform(label3)
            label4 = self.target_transform(label4)
        return image, label1, label2, label3, label4, img_path


def denorm(x):
        """Convert the range from [-1, 1] to [0, 1]."""
        out = (x + 1) / 2
        return out.clamp_(0, 1)

import numpy as np
def label2onehot(labels, dim):
    """Convert label indices to one-hot vectors."""
    batch_size = labels.size(0)
    out = torch.zeros(batch_size, dim)
    out[np.arange(batch_size), labels.long()] = 1
    return out

def gradient_penalty(y, x):
    """Compute gradient penalty: (L2_norm(dy/dx) - 1)**2."""
    weight = torch.ones(y.size()).to(device)
    dydx = torch.autograd.grad(outputs=y,
                               inputs=x,
                               grad_outputs=weight,
                               retain_graph=True,
                               create_graph=True,
                               only_inputs=True)[0]

    dydx = dydx.view(dydx.size(0), -1)
    dydx_l2norm = torch.sqrt(torch.sum(dydx**2, dim=1))
    return torch.mean((dydx_l2norm-1)**2)


#MAIN
import sys
print('Start')
datatype = sys.argv[1] #2D, Depth
constraint = int(sys.argv[2]) #0,1,2,3,4


torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"


print(datatype + ', ' + 'Constraint: ' + str(constraint) )
if constraint == 0:
    folder_path = 'pretrain/'
elif constraint == 1:
    folder_path = 'de-id/'
    if datatype =='2D':
        para = 0.2
    else:
        para = 0.3
elif constraint == 2:
    folder_path = 'de-att/'
    if datatype =='2D':
        para = 0.03
    else:
        para = 0.03
elif constraint == 3:
    folder_path = 'combine/'
    para = 3
elif constraint == 4:
    folder_path = 'mix-id/'
    para = 3

dir_to_base = 'DRGAN/'                                                #*may require editing
train_label_filename = dir_to_base + '../train_label.txt'
test_label_filename = dir_to_base + '../test_label.txt'

data_path = dir_to_base + '../Data/' + datatype + '/'               #*may require editing
out_path = dir_to_base + 'constraint-'+datatype+'/'+ folder_path

if not os.path.exists(out_path):
    os.makedirs(out_path)

training_data = BU3DFEDataset(
    annotations_file = train_label_filename,
    img_dir = data_path,
    transform=True,
    train=True,
)

test_data = BU3DFEDataset(
    annotations_file = test_label_filename,
    img_dir = data_path,
    transform=True,
    train=False,
)

if constraint == 0:
    batch_size = 16
else:
    batch_size = 8

# Create data loaders.
train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

print(len(train_dataloader.dataset))
print(len(test_dataloader.dataset))

for X, y1, y2, y3, y4, X_path in test_dataloader:
    print("Shape of X [N, C, H, W]: ", X.shape)
    print("Shape of y1: ", y1.shape, y1.dtype)
    print("Shape of y2: ", y2.shape, y2.dtype)
    print("Shape of y3: ", y3.shape, y3.dtype)
    print("Shape of y4: ", y4.shape, y4.dtype)
    break


# Display image and label.
train_features, train_label1, train_label2, train_label3, train_label4, train_img_path = next(iter(train_dataloader))
print(f"Feature batch shape: {train_features.size()}")
print(f"Label1 batch shape: {train_label1.size()}")
print(f"Label2 batch shape: {train_label2.size()}")
print(f"Label3 batch shape: {train_label3.size()}")
print(f"Label4 batch shape: {train_label4.size()}")
img = train_features[0].squeeze().permute(1,2,0)
label1 = train_label1[0]
label2 = train_label2[0]
label3 = train_label3[0]
label4 = train_label4[0]

img = denorm(img)
#plt.imshow(img)
#plt.show()
print(f"Label1: {label1}")
print(f"Label2: {label2}")
print(f"Label3: {label3}")
print(f"Label4: {label4}")


# Get cpu or gpu device for training.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    map_location=lambda storage, loc: storage.cuda()
else:
    map_location='cpu'



## GAN Model Integration
## Generator:
from stargan import Generator
if constraint == 0 or constraint == 1 or constraint == 2:
    G = Generator()
    if constraint==0:
        G.load_state_dict(torch.load(dir_to_base + '200000-G.ckpt', map_location=map_location))
        G.main[0] = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
        if datatype=='Depth':                                                          #Enforce 1 channel output
            G.main[21] = nn.Conv2d(64, 1, kernel_size=7, stride=1, padding=3, bias=False)
    else:
        G.main[0] = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
        if datatype=='Depth':                                                          #Enforce 1 channel output
            G.main[21] = nn.Conv2d(64, 1, kernel_size=7, stride=1, padding=3, bias=False)
        G.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'pretrain/'+'model-G.pth'))
    G.to(device)
elif constraint == 3 or constraint == 4:
    G1 = Generator()
    G1.main[0] = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
    if datatype=='Depth':                                                          #Enforce 1 channel output
        G1.main[21] = nn.Conv2d(64, 1, kernel_size=7, stride=1, padding=3, bias=False)
    G1.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'de-id/'+'model-G.pth'))
    for param in G1.parameters():
        param.requires_grad = False
    G1.to(device)    
    G2 = Generator()
    G2.main[0] = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
    if datatype=='Depth':                                                          #Enforce 1 channel output
        G2.main[21] = nn.Conv2d(64, 1, kernel_size=7, stride=1, padding=3, bias=False)
    G2.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'de-att/'+'model-G.pth'))
    for param in G2.parameters():
        param.requires_grad = False
    G2.to(device)   

    G = Generator()
    if constraint == 3:
        G.main[0] = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
        if datatype=='Depth':                                                          #Enforce 1 channel output
            G.main[21] = nn.Conv2d(64, 1, kernel_size=7, stride=1, padding=3, bias=False)
        G.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'pretrain/'+'model-G.pth'))
        G.main[0] = nn.Conv2d(6, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
        if datatype=='Depth':
            G.main[0] = nn.Conv2d(2, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing

    elif constraint == 4:
        G.main[0] = nn.Conv2d(6, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
        if datatype=='Depth':
            G.main[0] = nn.Conv2d(2, 64, kernel_size=7, stride=1, padding=3, bias=False) #Disabled Editing
            G.main[21] = nn.Conv2d(64, 1, kernel_size=7, stride=1, padding=3, bias=False)
        G.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'combine/'+'model-G.pth'))
    G.to(device)

## Discriminator:
from stargan import Discriminator
D = Discriminator()
if constraint==0:
    D.load_state_dict(torch.load(dir_to_base + '200000-D.ckpt', map_location=map_location))
elif constraint == 1 or constraint == 2 or constraint == 3:
    D.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'pretrain/'+'model-D.pth'))
elif constraint == 4:
    D.load_state_dict(torch.load(dir_to_base + 'constraint-'+datatype+'/'+ 'combine/'+'model-D.pth'))
D.to(device)

## Classification Models
pretrain = True
if not constraint == 0:
    if datatype=='2D':
        model1 = models.resnet50(pretrained=pretrain) #2D, task 1, model 2
        model1.fc = nn.Linear(2048, 100)
        model1.load_state_dict(torch.load(dir_to_base + '../task/'+ 'identity/' + datatype + '/model' + str(2) + '/' +'model.pth'))
    else:
        model1 = models.densenet121(pretrained=pretrain) #Depth, task1, model 4
        model1.classifier = nn.Linear(1024, 100)
        model1.load_state_dict(torch.load(dir_to_base + '../task/'+ 'identity/' + datatype + '/model' + str(4) + '/' +'model.pth'))
    for param in model1.parameters():
        param.requires_grad = False
    model1.eval()
    model1.to(device)

    if datatype=='2D':
        model2 = models.resnet50(pretrained=pretrain) #2D, task2, model 2
        model2.fc = nn.Linear(2048, 6)
        model2.load_state_dict(torch.load(dir_to_base + '../task/'+ 'expression/' + datatype + '/model' + str(2) + '/' +'model.pth'))
    else:
        model2 = models.densenet121(pretrained=pretrain) #Depth, task 2, model 4
        model2.classifier = nn.Linear(1024, 6)
        model2.load_state_dict(torch.load(dir_to_base + '../task/'+ 'expression/' + datatype + '/model' + str(4) + '/' +'model.pth'))
    for param in model2.parameters():
        param.requires_grad = False
    model2.eval()
    model2.to(device)

    model3 = models.resnet50(pretrained=pretrain) #2D, task3, model 2
    model3.fc = nn.Linear(2048, 2)
    model3.load_state_dict(torch.load(dir_to_base + '../task/'+ 'gender/' + datatype + '/model' + str(2) + '/' +'model.pth'))
    for param in model3.parameters():
        param.requires_grad = False
    model3.eval()
    model3.to(device)

    model4 = models.resnet50(pretrained=pretrain) #2D, task4, model 2
    model4.fc = nn.Linear(2048, 6)
    model4.load_state_dict(torch.load(dir_to_base + '../task/'+ 'ethnicity/' + datatype + '/model' + str(2) + '/' +'model.pth'))
    for param in model4.parameters():
        param.requires_grad = False
    model4.eval()
    model4.to(device)



g_optimizer = torch.optim.Adam(G.parameters(), lr=0.0001) #0.0001
d_optimizer = torch.optim.Adam(D.parameters(), lr=0.0001) #0.0001
loss_fn = nn.CrossEntropyLoss()

epoch_start = 0
if constraint == 0:
    num_epochs = 50
elif constraint == 1 or constraint == 2 or constraint == 3:
    epoch_start = 0
    num_epochs = 15
elif constraint == 4:
    epoch_start = 0
    num_epochs = 500


for epoch in range(epoch_start, num_epochs):
    for i, (X, y1, y2, y3, y4, X_path) in enumerate(train_dataloader):
        X, y1, y2, y3, y4 = X.to(device), y1.to(device), y2.to(device), y3.to(device), y4.to(device)
        x_real = X
        label_org1 = y1
        label_org2 = y2
        label_org3 = y3
        label_org4 = y4

        # =================================================================================== #
        #                             1. Train the discriminator                              #
        # =================================================================================== #

        # Compute loss with real images.
        out_src  = D(x_real)
        d_loss_real = - torch.mean(out_src)
        d_loss_cls = 0

        # Compute loss with fake images.
        if constraint == 0 or constraint == 1 or constraint == 2:
            x_fake = G(x_real)
        elif constraint == 3:
            x_fake1 = G1(x_real).detach()
            x_fake2 = G2(x_real).detach()
            x_fake = G(torch.cat((x_fake1,x_fake2),1))
        elif constraint == 4:
            x_fake1 = G1(x_real).detach()
            x_fake2 = G2(x_real).detach()
            temp = torch.clone(x_fake2)
            this_batch_size = x_real.size(0)
            for idx in range(0,this_batch_size):
                x_fake2[idx,:,:,:] = temp[(idx+1)%this_batch_size,:,:,:]
            x_fake = G(torch.cat((x_fake1,x_fake2),1))


        if datatype=='Depth':                                              #Enforce 1 channel output 
            x_fake = x_fake.repeat(1,3,1,1)
            
        out_src = D(x_fake.detach())
        d_loss_fake = torch.mean(out_src)

        # Compute loss for gradient penalty.
        alpha = torch.rand(x_real.size(0), 1, 1, 1).to(device)
        x_hat = (alpha * x_real.data + (1 - alpha) * x_fake.data).requires_grad_(True)
        out_src = D(x_hat)
        d_loss_gp = gradient_penalty(out_src, x_hat)

        # Backward and optimize.
        lambda_adv = 1
        lambda_gp = 10
        d_loss = lambda_adv*(d_loss_real + d_loss_fake) + lambda_gp * d_loss_gp
        g_optimizer.zero_grad()
        d_optimizer.zero_grad()
        d_loss.backward()
        d_optimizer.step()

        # Logging.
        loss = {}
        loss['D/loss_real'] = d_loss_real.item()
        loss['D/loss_fake'] = d_loss_fake.item()
        loss['D/loss_gp'] = d_loss_gp.item()

        # =================================================================================== #
        #                               2. Train the generator                                #
        # =================================================================================== #
        if (i+1) % 5 == 0:
            if constraint == 0 or constraint == 1 or constraint == 2:
                x_fake = G(x_real)
            elif constraint == 3:
                x_fake1 = G1(x_real).detach()
                x_fake2 = G2(x_real).detach()
                x_fake = G(torch.cat((x_fake1,x_fake2),1))
            elif constraint == 4:
                x_fake1 = G1(x_real).detach()
                x_fake2 = G2(x_real).detach()
                temp = torch.clone(x_fake2)
                tempy = torch.clone(y1)
                tempr = torch.clone(x_real)
                this_batch_size = x_real.size(0)
                for idx in range(0,this_batch_size):
                    x_fake2[idx,:,:,:] = temp[(idx+1)%this_batch_size,:,:,:]
                    y1[idx] = tempy[(idx+1)%this_batch_size]
                    x_real[idx,:,:,:] = tempr[(idx+1)%this_batch_size,:,:,:]
                x_fake = G(torch.cat((x_fake1,x_fake2),1))


            if datatype=='Depth':                                              #Enforce 1 channel output 
                x_fake = x_fake.repeat(1,3,1,1)
                
            out_src = D(x_fake)
            g_loss_fake = - torch.mean(out_src)

            if constraint == 0:
                g_loss_constraint = 0
            else:
                loss_constraint_att = loss_fn(model2(x_fake), y2)+loss_fn(model3(x_fake),y3)+loss_fn(model4(x_fake),y4)
                loss_constraint_id = loss_fn(model1(x_fake), y1)
                if constraint == 1:
                    g_loss_constraint = -para*loss_constraint_id + loss_constraint_att
                elif constraint == 2:
                    g_loss_constraint = loss_constraint_id - para*loss_constraint_att
                elif constraint == 3 or constraint == 4:
                    g_loss_constraint = para*loss_constraint_id + loss_constraint_att


            g_loss_rec = torch.mean(torch.abs(x_real - x_fake))

            # Backward and optimize.
            lambda_adv = 1
            lambda_rec = 10
            if constraint == 4:
                lambda_rec = 0
            lambda_constraint = 10

            g_loss = lambda_adv*g_loss_fake + lambda_rec * g_loss_rec + lambda_constraint * g_loss_constraint

            g_optimizer.zero_grad()
            d_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()

            # Logging.
            loss['G/loss_fake'] = g_loss_fake.item()
            loss['G/loss_rec'] = g_loss_rec.item()
            if not constraint == 0:
                loss['G/loss_constraint'] = g_loss_constraint.item()
                loss['G/loss_constraint_id'] = loss_constraint_id.item()
                loss['G/loss_constraint_att'] = loss_constraint_att.item()

        # =================================================================================== #
        #                                 4. Miscellaneous                                    #
        # =================================================================================== #

        # Print out training information.
        #torch.set_printoptions(precision=30)
        if (i+1) % 20 == 0:
            log = "Epoch [{}/{}], Iteration [{}/{}]".format(epoch+1, num_epochs, i+1, len(train_dataloader))
            for tag, value in loss.items():
                #log += ", {}: {:.4f}".format(tag, value)
                log += ", {}: {:.4f}".format(tag, value)
            print(log)
    

torch.save(G.state_dict(), os.path.join(out_path, 'model-G.pth'))
torch.save(D.state_dict(), os.path.join(out_path, 'model-D.pth'))
print("Saved PyTorch Model State")


G.load_state_dict(torch.load(out_path + 'model-G.pth'))

## Image Generation
if constraint == 4:
    source_label_filename = dir_to_base + '../source_label.txt'
    source_data = BU3DFEDataset(
        annotations_file = source_label_filename,
        img_dir = data_path,
        transform=True,
        train=False,
    )
    source_dataloader = DataLoader(source_data, batch_size=4, shuffle=False)
    X, y1, y2, y3, y4, X_path = next(iter(source_dataloader))
    x_real = X.to(device)
    x_fake2_fix = G2(x_real).detach()

from torchvision.utils import save_image
with torch.no_grad():
    for i, (X, y1, y2, y3, y4, X_path) in enumerate(test_dataloader):
        X, y1, y2, y3, y4 = X.to(device), y1.to(device), y2.to(device), y3.to(device), y4.to(device)
        x_real = X
        print ('Iter [{}/{}] '.format(i+1, len(test_dataloader)))

        if constraint == 0 or constraint == 1 or constraint == 2:
            x_fake = G(x_real)
            x_fake = denorm(x_fake)
        elif constraint == 3:
            x_fake1 = G1(x_real).detach()
            x_fake2 = G2(x_real).detach()
            x_fake = G(torch.cat((x_fake1,x_fake2),1))
            x_fake = denorm(x_fake)
        elif constraint == 4:
            x_fake1 = G1(x_real).detach()
            x_fake2_fix0_batch = x_fake2_fix[0,:,:,:].repeat(x_real.size(0),1,1,1)
            x_fake_mix0 = G(torch.cat((x_fake1, x_fake2_fix0_batch),1))
            x_fake_mix0 = denorm(x_fake_mix0)
            x_fake2_fix1_batch = x_fake2_fix[1,:,:,:].repeat(x_real.size(0),1,1,1)
            x_fake_mix1 = G(torch.cat((x_fake1, x_fake2_fix1_batch),1))
            x_fake_mix1 = denorm(x_fake_mix1)
            x_fake2_fix2_batch = x_fake2_fix[2,:,:,:].repeat(x_real.size(0),1,1,1)
            x_fake_mix2 = G(torch.cat((x_fake1, x_fake2_fix2_batch),1))
            x_fake_mix2 = denorm(x_fake_mix2)
            x_fake2_fix3_batch = x_fake2_fix[3,:,:,:].repeat(x_real.size(0),1,1,1)
            x_fake_mix3 = G(torch.cat((x_fake1, x_fake2_fix3_batch),1))
            x_fake_mix3 = denorm(x_fake_mix3)
        
        if not constraint == 4:
            for f,r in zip(X_path, x_fake):
                f_a = f[0:6]
                if not os.path.exists(out_path+'processed/'+f_a):
                    os.makedirs(out_path+'processed/'+f_a)
                save_image(r, out_path+'processed/'+f)
        else:
            for f,r0,r1,r2,r3 in zip(X_path, x_fake_mix0, x_fake_mix1, x_fake_mix2, x_fake_mix3):
                f_a = f[0:6]
                if not os.path.exists(out_path+'processed0/'+f_a):
                    os.makedirs(out_path+'processed0/'+f_a)
                save_image(r0, out_path+'processed0/'+f)
                if not os.path.exists(out_path+'processed1/'+f_a):
                    os.makedirs(out_path+'processed1/'+f_a)
                save_image(r1, out_path+'processed1/'+f)
                if not os.path.exists(out_path+'processed2/'+f_a):
                    os.makedirs(out_path+'processed2/'+f_a)
                save_image(r2, out_path+'processed2/'+f)
                if not os.path.exists(out_path+'processed3/'+f_a):
                    os.makedirs(out_path+'processed3/'+f_a)
                save_image(r3, out_path+'processed3/'+f)

            
## Visual Inspection
X, y1, y2, y3, y4, X_path = next(iter(test_dataloader))

img = X[0].squeeze().permute(1,2,0)
img = denorm(img)
#plt.imshow(img)
#plt.show()

x_real = X.to(device)
if constraint == 0 or constraint == 1 or constraint == 2:
    x_fake = G(x_real)
elif constraint == 3 or constraint == 4:
    x_fake1 = G1(x_real).detach()
    x_fake2 = G2(x_real).detach()
    x_fake = G(torch.cat((x_fake1,x_fake2),1))


rec = x_fake.cpu().detach()
if datatype=='Depth':
    img = rec[0].squeeze()
else:
    img = rec[0].squeeze().permute(1,2,0)
img = denorm(img)
#plt.imshow(img, cmap='gray')
#plt.show()

print(torch.min(X), torch.max(X))
print(torch.min(rec), torch.max(rec))
