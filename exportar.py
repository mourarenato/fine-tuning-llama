from unsloth import FastLanguageModel
import torch

max_seq_length = 2048
dtype = None
load_in_4bit = True

# 1. Carregar o modelo e o adaptador salvo
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="outputs/checkpoint-60",  # Aponta direto para o checkpoint treinado
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# 2. Salvar o modelo fundido em formato GGUF (quantizado para 4-bits, ideal para PC/CPU)
print("--- SALVANDO E EXPORTANDO PARA GGUF ---")
model.save_pretrained_gguf(
    "modelo_exportado", tokenizer, quantization_method="q4_k_m"
)
print("--- EXPORTAÇÃO CONCLUÍDA COM SUCESSO! ---")