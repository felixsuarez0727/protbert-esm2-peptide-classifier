from transformers import AutoModel, BertModel
import torch.nn as nn
import torch

class FeatureFusionClassifier(nn.Module):
    """
    Clasificador que fusiona las representaciones de ProtBERT y ESM2 para clasificación de péptidos.
    Congela los modelos base y entrena solo las capas superiores.
    """
    def __init__(self):
        """
        Inicializa los modelos preentrenados, la proyección y el clasificador.
        """
        super().__init__()
        self.bert = BertModel.from_pretrained("Rostlab/prot_bert_bfd")
        self.esm = AutoModel.from_pretrained("facebook/esm2_t30_150M_UR50D")
        
        for param in self.bert.parameters():
            param.requires_grad = False
        for param in self.esm.parameters():
            param.requires_grad = False
            
        self.projection = nn.Linear(640, 1024)  # Proyección para ESM2
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 2)
        )

    def forward(self, bert_input, esm_input):
        """
        Fusiona las salidas de ambos modelos y realiza la clasificación.
        Args:
            bert_input (dict): Entradas tokenizadas para ProtBERT.
            esm_input (dict): Entradas tokenizadas para ESM2.
        Returns:
            Tensor: Salida de logits para cada clase.
        """
        bert_out = self.bert(**bert_input).pooler_output
        esm_out = self.esm(**esm_input).pooler_output
        
        esm_proj = self.projection(esm_out)
        fused = bert_out + esm_proj
        
        return self.classifier(fused)
