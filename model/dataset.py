import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer, AutoTokenizer

class PepDataset(Dataset):
    """
    Dataset para secuencias peptídicas que tokeniza cada secuencia usando ProtBERT y ESM2.
    Devuelve un diccionario con las entradas tokenizadas y la etiqueta correspondiente.
    """
    def __init__(self, sequences, labels, max_length=1024):
        """
        Inicializa el dataset.
        Args:
            sequences (list or array): Secuencias de aminoácidos.
            labels (list or array): Etiquetas asociadas a cada secuencia.
            max_length (int): Longitud máxima para el padding/truncado de las secuencias.
        """
        self.sequences = sequences
        self.labels = labels
        self.bert_tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert_bfd", do_lower_case=False)
        self.esm_tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D")
        self.max_length = max_length

    def __len__(self):
        """
        Devuelve el número de muestras en el dataset.
        """
        return len(self.sequences)

    def __getitem__(self, idx):
        """
        Tokeniza la secuencia en la posición idx y devuelve las entradas para ambos modelos junto con la etiqueta.
        Args:
            idx (int): Índice de la muestra.
        Returns:
            dict: Diccionario con 'bert_input', 'esm_input' y 'label'.
        """
        sequence = self.sequences[idx]
        bert_input = self.bert_tokenizer(
            " ".join(sequence),
            padding='max_length',
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        bert_input = {k: v.squeeze(0) for k, v in bert_input.items()}
        esm_input = self.esm_tokenizer(
            sequence,
            padding='max_length',
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        esm_input = {k: v.squeeze(0) for k, v in esm_input.items()}
        return {
            'bert_input': bert_input,
            'esm_input': esm_input,
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }
