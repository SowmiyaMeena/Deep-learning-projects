import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Accuracy calculation
def accuracy(output, target):
    with torch.no_grad():
        preds = output.argmax(dim=1)
        correct = preds.eq(target).sum().item()
        return correct / target.size(0)

# Prediction function for one image
def predict(image_path, model, device):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # Ensure grayscale
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img = Image.open(image_path).convert('RGBA')  # Force grayscale
    img_tensor = transform(img).unsqueeze(0).to(device)  # Add batch dim

    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(dim=1).item()

    # Show image
    img_show = Image.open(image_path).convert('L').resize((28, 28))
    plt.imshow(img, cmap='gray')
    plt.title(f'Predicted: {pred}')
    plt.axis('off')
    plt.show()

    return pred
