# 1. IMPORTAR UNSLOTH PRIMEIRO
from unsloth import FastLanguageModel
import torch

max_seq_length = 2048
dtype = None
load_in_4bit = True

# 2. Carregar o modelo base original e o tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-Instruct",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# 3. Carregar o seu adaptador treinado (a pasta outputs que o treino gerou)
# Se você salvou em outra pasta, basta alterar o caminho aqui
model.load_adapter("outputs/checkpoint-60")

# Habilitar modo de inferência rápida do Unsloth (deve acelerar a geração)
FastLanguageModel.for_inference(model)

# 4. Definir o prompt no mesmo formato que usamos no treino
prompt_template = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Response:
{}"""

# Faça a sua pergunta de teste aqui!
pergunta = (
    "Explique de forma simples o que é computação em nuvem para uma criança."
)

inputs = tokenizer(
    [prompt_template.format(pergunta, "")],
    return_tensors="pt",
).to("cuda")

print(f"\n--- PERGUNTA: {pergunta} ---\n")
print("Gerando resposta...")

# 5. Gerar a resposta
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    use_cache=True,
    temperature=0.7,
    top_p=0.9,
)
resposta = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

# Exibir o resultado formatado limpo
print("\n--- RESPOSTA DO MODELO ---")
print(resposta.split("### Response:")[-1].strip())