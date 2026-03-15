import torch
from torch.utils.data import DataLoader

from config import *
from dataset.ptbxl_dataset import PTBXLDataset
from models.cnn_model import ECGCNN
from models.transformer_model import ECGTransformer


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PTBXLDataset(DATA_PATH)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    cnn = ECGCNN(NUM_CLASSES).to(device)

    transformer = ECGTransformer(NUM_CLASSES).to(device)

    print("CNN parameters:", sum(p.numel() for p in cnn.parameters()))
    print("Transformer parameters:", sum(p.numel() for p in transformer.parameters()))


if __name__ == "__main__":
    main()