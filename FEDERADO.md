# FedAvg com imagens ou embeddings reais/sintéticos (DP opcional no CVAE)

O modo sintético usa CVAE com DP opcional e a difusão original. `client.py` implementa `NumPyClient`/`ClientApp`;
`server.py` implementa `ServerApp` com FedAvg, inspirado em `dp-robustness-evaluation`.
Somente o classificador (CNN ou MLP) é agregado. CVAE e difusão são independentes em cada cliente.
A simulação representa clientes na mesma máquina; não é uma implantação em máquinas remotas.

## Experimento atual: embeddings CVAE + MLP

O modo CVAE + MLP usa `input_space: "embeddings"` e `use_synthetic: true`.
Com `use_synthetic: false`, a mesma MLP treina em embeddings reais. O arquivo de
configuração define o modo da execução; os exemplos abaixo usam 5 clientes,
20 rodadas e saída em `./dino_cvae_fedavg`. A configuração fornecida usa a GPU
Apple (`device: "mps"`, `client_gpus: 0`), com um cliente por vez.

```text
Treino local: imagens train -> DINOv2 congelado -> CVAE local -> embeddings sintéticos -> MLP
Avaliação:    imagens reais val/test -> mesmo DINOv2 congelado -> MLP global
```

O CVAE mantém sua arquitetura e perda: padronização ajustada somente no treino
interno e seleção da melhor época na validação interna. `CVAE.gerar()` amostra o
latente e devolve vetores de 384 dimensões na escala original do DINOv2 ViT-S/14.
É gerado um embedding por rótulo da partição local completa, preservando as contagens
por classe. Classes ausentes não são inventadas. Não há mistura com embeddings reais
no treino da MLP sintética. CVAE e backbone não participam do FedAvg.

A MLP usa `LayerNorm(384)`, seguida de três blocos
`Linear -> LayerNorm -> GELU -> Dropout(0.2)`, com larguras 512, 256 e 128,
e uma camada linear de saída com um logit por classe. A perda é entropia cruzada;
o otimizador local é AdamW com LR `classifier_lr` e `weight_decay: 0.0001`.
LayerNorm opera por exemplo; não há estatísticas BatchNorm por cliente.
O carregador preserva vetores float32, sem normalização de pixels nem z-score local adicional.

A difusão e `gerar.py` não são importados ou executados nesse caminho. Parâmetros
como `warmup`, `diffusion_epochs`, `steps` e `guidance` são ignorados, inclusive na
assinatura do cache. O DINOv2 continua necessário para treinar o CVAE e avaliar a MLP.

| `input_space` | `use_synthetic` | Dados de treino | Classificador |
| --- | --- | --- | --- |
| `images` | `false` | Imagens reais | CNN original com Adam |
| `images` | `true` | Imagens CVAE + difusão | CNN original com Adam |
| `embeddings` | `false` | Embeddings reais do DINOv2 | MLP com AdamW |
| `embeddings` | `true` | Embeddings sintéticos do CVAE | MLP com AdamW |

Para comparar a MLP em embeddings reais e sintéticos, altere apenas `use_synthetic`
e mantenha particionamento, seed, arquitetura e hiperparâmetros iguais.
Configurações antigas sem `input_space` usam `images`; sem `use_synthetic`, usam `true`.

Embeddings reais de avaliação são extraídos uma vez por cache, incluindo quando
Flower recria um cliente. O split `val` é avaliado a cada rodada, com rodada zero
centralizada; `test` só é aberto após treino e validações locais finais bem-sucedidos.
Nenhum parâmetro de normalização ou gerador é ajustado em `val` ou `test`.

```text
/output/<assinatura>/
  client_000/
    synthetic_embeddings.npz   # embeddings float32 (N, D), labels int64 (N,)
    real_val_limit_0.npz       # embeddings reais da validação local
  client_001/...
  server/
    real_val_limit_0.npz
    real_test_limit_0.npz      # criado somente ao final
  runs/<execucao>/
    config.json
    history.json          # histórico completo por rodada
    metric.json           # avaliação final limpa e com ruído, se habilitado
    classifier.pt
```

Com `use_synthetic: false`, os clientes mantêm `real_train_limit_0.npz` em vez de
`synthetic_embeddings.npz`. Os nomes incluem o limite de subamostragem para evitar
reutilizar uma validação de tamanho diferente. A assinatura separa fonte, backbone,
particionamento, representação e modo real/sintético. Alterar a arquitetura/LR da
MLP reutiliza os embeddings. O checkpoint registra `model_spec` (tipo, dimensão de
entrada, camadas, dropout, backbone e classes), além da configuração e pesos.

## Robustez gaussiana somente no teste final

O bloco opcional abaixo está habilitado explicitamente em `config_federado.json`:

```json
"robustness": {
  "enabled": true,
  "sigmas": [0.0, 0.08, 0.16, 0.28],
  "noise_seed": 42
}
```

Se o bloco estiver ausente ou `enabled` for `false`, o comportamento anterior é
mantido: validação limpa durante as rodadas e apenas teste limpo no final.
Essa avaliação funciona com `input_space: "images"` (CNN) e `"embeddings"`
(DINOv2 + MLP), com treino real ou sintético conforme `use_synthetic`.
Na CNN, o ruído é aplicado aos pixels em `[0,1]`, seguido de clipping e
normalização para `[-1,1]`, preservando resolução e canais, sem passar pelo DINOv2.
As corrupções oficiais CIFAR-10-C/TissueMNIST-C também são entregues diretamente à CNN.

Somente após a agregação FedAvg da última rodada (`rounds`, atualmente 20),
a validação centralizada e as validações locais finais bem-sucedidas, o servidor
usa os pesos globais finais para avaliar o teste limpo e as três corrupções.
Os mesmos pesos são usados nas quatro condições, em modo de avaliação, sem
treinamento adicional. O resultado limpo já calculado é reutilizado para sigma 0.
Não há avaliações com ruído nas rodadas anteriores nem em `val`.

O ruído atua sobre os pixels das imagens reais de `test`, não sobre seus embeddings:

```text
uint8 -> float32 [0,1] -> canais RGB -> N(0, sigma²) independente por pixel/canal
      -> clipping [0,1] -> resize bilinear 224x224 -> normalização ImageNet -> DINOv2
```

Para imagens de um canal, a repetição para RGB ocorre antes do ruído, para que
os canais recebam ruídos independentes. O caminho sigma 0 conserva o
pré-processamento original. Um gerador NumPy local usa `noise_seed`, preserva
as sementes globais do treino e produz o mesmo ruído independentemente do lote
de extração. Usar a mesma seed nas intensidades mantém o padrão gaussiano para
comparar seu efeito em escalas diferentes. Os quatro testes usam os mesmos
exemplos e rótulos, respeitando `limit_eval`.

Caches corrompidos têm nomes próprios contendo `gaussian_pre_resize_v3`, sigma exato e seed,
além do split/limite. Eles também armazenam sigma e seed no NPZ, que são conferidos
na leitura. O cache limpo `real_test_limit_<limite>.npz` nunca é usado como cache
de uma condição com sigma positivo. Mudar opções de robustez não altera a
assinatura dos dados de treino; muda somente a condição do cache corrompido.
O identificador `gaussian_pre_resize_v3` também impede reutilizar caches da ordem
anterior, que adicionava ruído após o redimensionamento.

`metric.json` contém um objeto com os campos `test_loss`, `test_accuracy`,
`test_balanced_accuracy` e `test_f1_macro` do teste limpo. Acrescenta
`robustness.noise`, `robustness.noise_seed` e `robustness.conditions`, uma lista de
quatro entradas com:

- `sigma`, `loss`, `accuracy`, `balanced_accuracy`, `f1_macro`;
- `accuracy_drop`, `balanced_accuracy_drop`, `f1_macro_drop`: valor limpo menos
  valor da condição, em escala absoluta (multiplique por 100 para pontos percentuais);
- `loss_increase`: loss da condição menos loss limpa.

Na condição limpa todas as diferenças são zero. Diferenças negativas indicam
melhora naquela condição; elas não são truncadas. O status `completed`, o
checkpoint final e `metric.json` são gravados após concluir também a robustez habilitada.
O último registro de `history.json` preserva esses mesmos resultados junto ao histórico da rodada final.

## FedAvg somente com dados reais

Para usar imagens reais, configure `"input_space": "images"` e `"use_synthetic": false`.
Para rodar somente com dados reais, execute `python3 federado.py`
nessa pasta: cada cliente treina a CNN diretamente em sua partição real do split `train`,
sem carregar o DINOv2, extrair embeddings, treinar CVAE/difusão ou criar `synthetic.npz`.
O particionamento, FedAvg, hiperparâmetros da CNN e avaliações reais em `val`/`test`
seguem o mesmo fluxo. A ponderação usa o número de imagens reais de cada cliente.

Para voltar ao fluxo sintético descrito abaixo, altere para `"use_synthetic": true`.
Configurações antigas sem esse campo mantêm o comportamento sintético.
Os modos usam diretórios de assinatura distintos; no modo de imagens reais, parâmetros de `generator`
são ignorados e podem ser omitidos. O modo real salva apenas os artefatos da execução em
`<output>/<assinatura>/runs/<execucao>/`: `config.json`, `history.json`, `metric.json` e `classifier.pt`.

## Execução

Use Python 3.11 em um ambiente virtual e instale `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -u experiment.py --runs 10 --base-seed 42
```

Com `auto_download: true`, `dados.py` prepara automaticamente o PathMNIST 64x64
na primeira execução. Usa somente o espelho comunitário
[`MagnusSa/medmnist`](https://huggingface.co/datasets/MagnusSa/medmnist), fixado no
commit `b58314ec16d8dc43209b91aeaac7b80f254e33bd`. Não há script de preparação
separado nem tentativa de download pelo Zenodo.

O arquivo é salvo em `<data>/pathmnist_64.npz` (padrão: `./dataset`), compartilhado
pelas dez repetições. O NPZ contém a origem em `source_repo` e `source_revision`,
sem arquivo auxiliar. A publicação é atômica: uma falha não deixa um NPZ incompleto
para ser usado no próximo treinamento. Arquivos locais existentes são reutilizados.
Os metadados básicos de PathMNIST estão disponíveis no código, mesmo sem `metadata/`.

A conversão verifica contagens de 89996/10004/7180 em treino/validação/teste,
imagens RGB uint8 de 64x64 e rótulos inteiros de 0 a 8, preservando a ordem e os
splits do espelho. Não redimensiona ou reparticiona as imagens. Isso não demonstra
identidade dos pixels/rótulos com o NPZ oficial. Outros datasets/resoluções requerem
um NPZ local; o download integrado atende PathMNIST 64x64.

No Mac, `device: "mps"` seleciona a GPU Apple, com `client_gpus: 0` para não
reservar GPUs CUDA no Ray e `max_parallel_clients: 1`. A disponibilidade do MPS
é verificada antes do download. `device: "auto"` escolhe CUDA, MPS ou CPU nessa
ordem. O treinamento completo com GPU MPS não faz parte dos testes locais.

Para repetir o experimento completo em processos separados:

```bash
python3 experiment.py --runs 5
python3 experiment.py --runs 10 --base-seed 42 --output ./output/experiments
```

Para usar o Google Colab, abra `colab_experiments.ipynb`, selecione GPU e execute
as células na ordem. Envie `projeto_colab.zip` na célula de carregamento do projeto.
O notebook instala as dependências em Python 3.11, permite editar a configuração
e a quantidade de repetições e salva os resultados em
`Meu Drive/experimentos_cvae/<nome_do_experimento>/`.

O ZIP é uma cópia do código e do JSON no momento de sua preparação. Se mudar
esses arquivos, gere novamente o pacote a partir da raiz do projeto antes de
enviá-lo ao Colab:

```bash
python3 -m zipfile -c projeto_colab.zip *.py requirements.txt config_federado.json metadata
```

O arquivo chamado pelo executor é `federado.py`, que também aceita
`--config caminho/config.json`. `experiment.py` aceita esse mesmo argumento;
sem ele, usa `config_federado.json` ao lado do script. O comando sem `--runs`
faz cinco treinamentos sequenciais. Ele não modifica a configuração original.

Cada chamada cria um grupo novo em `<output>/experiments/<execucao>/`, ou no
diretório indicado por `--output`. A seed base (por padrão, `seed` da configuração)
sorteia seeds distintas e reproduzíveis para as repetições; `summary.json` registra
a lista completa antes do primeiro treinamento. Repetir a mesma seed base repete
a lista, mas cria saídas novas e refaz os treinamentos e dados sintéticos.

Cada `seed_<seed>/config.json` registra a configuração daquela repetição. Seu
diretório `output/` guarda os caches exclusivos e os resultados normais do
`federado.py`: `<assinatura>/runs/<execucao>/history.json`, `metric.json` e
`classifier.pt`. Nenhum cache sintético de outro treinamento é reutilizado.
Os caminhos de dados continuam relativos à configuração original; os pesos
congelados do backbone podem continuar usando o cache global do PyTorch.

O executor exige `limit_eval: 0`, preservando o teste oficial completo.
Particionamento dos clientes, geradores e classificador variam com a seed de
treinamento. As intensidades de ruído e `robustness.noise_seed` ficam fixas;
se a seed de ruído for omitida, usa-se a `seed` da configuração original.

O `summary.json` do grupo guarda as seeds, configurações e métricas de
cada repetição. `statistics.clean` contém loss, acurácia, acurácia balanceada e
F1 macro; `statistics.robustness.conditions` separa cada sigma. Cada estatística
contém `values`, `mean`, `std` e `n`. O desvio é amostral (`ddof=1`); com apenas
uma execução concluída, `std` é `null`.

O executor para no primeiro erro e mostra o traceback normal, sem iniciar as
próximas seeds. Ctrl+C também interrompe o grupo. O resumo é salvo antes do
primeiro treinamento e atualizado após cada execução concluída, preservando
as métricas já obtidas e a quantidade de treinamentos concluídos.

No Flautim, envie o pacote atualizado `cvae-diff-federado.zip`, com os arquivos
diretamente na raiz do ZIP. Ele usa a configuração de `experiment ` (nome com espaço
no final), que grava os resultados em `/output`. Os arquivos correspondentes da
raiz do repositório estão sincronizados com esse fluxo e configuração.
Submeta um novo job com os arquivos
atualizados; mudanças locais não alteram o código de um job já iniciado.

No modo de imagens sintéticas, cada execução inicia o Flower. Na primeira chamada de treino de cada cliente selecionado,
o próprio cliente obtém sua partição e treina CVAE + difusão para criar seu cache, se ele
ainda não existir. Nas chamadas seguintes, inclusive quando o Flower recria o cliente,
o cache em disco é reutilizado. Clientes não selecionados ainda não geram imagens.
`generator.dp.enabled` é `false` por padrão: o CVAE mantém seu treino Adam original.
Com `true`, Opacus 1.5.4 aplica clipping e ruído aos gradientes do encoder e decoder
completos, mantendo Adam com LR 0.001 e usando
`epsilon`, `delta`, `max_grad_norm`, as épocas e o lote já configurados. A amostragem
Poisson pode produzir lotes de tamanho variável, inclusive vazios. A difusão não recebe DP.
Normalização, validação, seleção do checkpoint e contagens dos rótulos continuam
sem mecanismos de privatização; esta opção protege somente as atualizações por gradiente.

As imagens reais são lidas diretamente do NPZ com `np.load`; o modo de embeddings cria os caches descritos acima.
Essa implementação carrega o split inteiro na RAM antes de aplicar `limit_train`,
`limit_eval` ou selecionar as imagens do cliente. Clientes simultâneos podem consumir
bastante memória, principalmente em 224x224.

## Parâmetros

Edite `config_federado.json`, sempre carregado da mesma pasta de `federado.py`.
Caminhos relativos são resolvidos a partir desse arquivo.

| Parâmetro | Efeito |
| --- | --- |
| `dataset`, `size`, `data` | MedMNIST e arquivo NPZ original |
| `num_clients` | Número de partições/clientes |
| `partition` | `iid` (embaralhamento aleatório) ou `dirichlet` (não-IID por classe) |
| `alpha` | Concentração Dirichlet; menor implica maior heterogeneidade |
| `min_client_size` | Mínimo de exemplos locais; erro se inviável |
| `seed` | Reproduz particionamento e sementes de treino/geração |
| `limit_train`, `limit_eval` | Subamostragem global para testes; zero usa tudo |
| `input_space` | `images`: CNN; `embeddings`: MLP sobre vetores DINOv2. Padrão: `images` |
| `use_synthetic` | `false`: dados reais; `true`: dados sintéticos na representação escolhida. Padrão: `true` |
| `rounds`, `fraction_fit`, `local_epochs` | Rodadas, participação e épocas da CNN |
| `batch_size`, `classifier_lr` | Lote e LR do classificador (CNN ou MLP) |
| `classifier_width` | Largura da CNN, usada somente com imagens |
| `mlp.hidden_dims`, `mlp.dropout`, `mlp.weight_decay` | Camadas ocultas, dropout e regularização AdamW no modo de embeddings |
| `robustness.enabled`, `robustness.sigmas`, `robustness.noise_seed` | Avaliação gaussiana opcional exclusivamente no teste final; desativada quando omitida |
| `device` | `auto` escolhe CUDA se disponível, senão CPU; aceita dispositivo explícito |
| `client_cpus`, `client_gpus` | Recursos Ray por cliente durante o Flower |
| `max_parallel_clients` | Máximo de clientes simultâneos; padrão 1 para reduzir o uso de RAM |
| `generator` | Backbone, CVAE, U-Net, treino, validação e amostragem |
| `generator.dp` | DP opcional do CVAE: `enabled: false`, `epsilon: 8.0`, `delta: 1e-5`, `max_grad_norm: 1.0` |

Para GPU, use `device: "cuda"` e `client_gpus: 1.0`. O Ray controla os recursos tanto da preparação local dos geradores quanto do treino da CNN.
O limite de paralelismo restringe as CPUs lógicas expostas ao Ray; cada cliente reserva
pelo menos uma CPU lógica. Com a configuração padrão, os cinco clientes executam em
sequência, mas todos continuam participando de cada rodada. Isso evita multiplicar
na RAM o carregamento do dataset, do backbone e da U-Net.
O limite não garante que um cliente isolado caiba na memória; nesse caso, reduza os
lotes do gerador ou aumente a RAM disponível. Aumente o paralelismo somente após medir
o pico de memória de um cliente.
A configuração atual usa CUDA e reserva uma GPU por cliente. Para executar em CPU,
use `device: "cpu"` e `client_gpus: 0.0`.
O início do log mostra o caminho da configuração, o dispositivo, a GPU disponível
no processo principal e o limite de clientes simultâneos. Se CUDA foi solicitada
e não houver GPU disponível, a execução termina antes de carregar os dados.
A primeira participação de cada cliente demora mais por incluir a geração. DINOv2 pode
baixar pesos na primeira execução. O teste completo exige dados e treinamento dos geradores.

No modo sintético ou de embeddings, antes de iniciar o Flower, `federado.py` carrega o backbone em CPU para preparar o cache
automático do PyTorch. Isso reproduz a ordem da referência, cujo servidor carrega DINOv2
na avaliação inicial, antes do treino dos clientes, e evita downloads simultâneos dos
mesmos pesos. ViT-S/14 usa a mesma chamada ao `torch.hub` e a mesma segunda tentativa
da referência; não é necessário enviar pesos manualmente quando o download HTTPS funciona.
Se ambas as tentativas falharem, o erro é propagado antes de iniciar a simulação.

O carregamento dos pesos, a transferência do backbone para o dispositivo e o primeiro
lote de embeddings registram início e conclusão com duração. Se uma dessas etapas
demorar mais de 120 segundos, `faulthandler` imprime a pilha de execução a cada
120 segundos para identificar a operação em espera. Essa mensagem de diagnóstico
não encerra o processo. Durante a extração, o progresso é registrado após o primeiro
lote, ao final e aproximadamente a cada 30 segundos, entre lotes.

Para um ensaio pequeno, use 2 clientes, `limit_train: 40`, `limit_eval: 20`, uma época para
cada gerador, uma rodada e poucos passos de amostragem. Isso verifica execução, não qualidade.

## Dados, contagens e avaliação

Os splits oficiais `train` e `val` são particionados separadamente. IID não força as mesmas proporções de classes;
é um embaralhamento aleatório com tamanhos quase iguais. O particionamento usa `IidPartitioner` e `DirichletPartitioner` do Flower Datasets,
com embaralhamento reproduzível pela seed. Dirichlet usa `min_partition_size` e
`self_balancing=True`, como na referência `dp-robustness-evaluation`; a biblioteca
repete o sorteio quando necessário para atingir o mínimo local.
`limit_eval` seleciona um subconjunto global de validação antes de sua divisão entre clientes.
A validação requer pelo menos um exemplo por cliente e usa mínimo local de um, pois não há
separação adicional nesse split. Seed e configuração fixas reproduzem a mesma partição
em todas as rodadas. A divisão de `val` não garante proporções idênticas às do treino local.

No modo de imagens sintéticas, cada gerador separa `generator.validation_fraction` dos dados locais por classe para selecionar
o CVAE e acompanhar a difusão. Pelo menos um exemplo de cada classe fica no treino. Classes
com um único exemplo ficam integralmente no treino. O fluxo pressupõe dados locais
suficientes para formar uma validação não vazia. O CVAE seleciona a menor perda de
validação e a difusão usa o EMA final. A contagem sintética usa a partição local
completa, incluindo seu holdout: 10 rótulos A e 7 B produzem exatamente 10 imagens A e 7 B.
Classes ausentes não são geradas. Não há balanceamento nem mistura com imagens reais na CNN.
O treinamento segue os módulos originais: o CVAE usa amostragem aleatória na validação e
a difusão descarta o último lote incompleto quando já há lotes completos. O embaralhamento
dos rótulos na geração muda somente a ordem das classes.

FedAvg pondera pelo número de exemplos usados no treino local. A CNN de imagens usa
normalização em [-1, 1]. O servidor avalia no split oficial `val` a cada rodada (incluindo
rodada zero) e em `test` somente no fim; esses splits nunca treinam os geradores ou a CNN.
A avaliação centralizada e a avaliação local dos clientes calculam:

- `accuracy`: proporção de exemplos classificados corretamente.
- `balanced_accuracy`: média do recall das classes presentes nos rótulos reais.
- `f1_macro`: média do F1 das classes presentes nos rótulos reais, com o mesmo peso por classe.

As métricas são calculadas sobre a matriz de confusão de todo o split, sem fazer média
das métricas de cada lote. A política para classes ausentes segue `dp-robustness-evaluation`.
Os valores ficam entre 0 e 1. A validação retorna as três métricas ao Flower a cada rodada;
o checkpoint final não representa seleção pelo melhor teste.
Após a agregação de cada rodada, todos os clientes avaliam os pesos globais em sua própria
partição real de `val`, inclusive clientes que não participaram do treino naquela rodada.
`FlowerClient.evaluate()` não prepara geradores nem carrega imagens sintéticas: essa
avaliação é independente do holdout interno do gerador. A rodada zero tem apenas avaliação
centralizada. As métricas locais ficam separadas por cliente, sem média de F1 ou de acurácia
balanceada entre clientes. Somente a perda local tem uma média ponderada retornada ao Flower.
`history.json` inclui `train_loss` ponderada, número de clientes e falhas por rodada,
além de `val_loss`, `val_accuracy`, `val_balanced_accuracy`, `val_f1_macro` e, ao final,
`test_loss`, `test_accuracy`, `test_balanced_accuracy`, `test_f1_macro`.
O campo `client_validation` de cada rodada contém entradas `client_000`, `client_001`, etc.,
cada uma com `num_examples`, `loss`, `accuracy`, `balanced_accuracy` e `f1_macro`.
Os estados são `initial`, `trained`, `completed` ou `failed`. Uma falha de treino ou avaliação
de cliente, ou rodada sem resultados, interrompe o experimento e registra `failed`.
O teste centralizado e o checkpoint final só são produzidos após as avaliações locais
da última rodada terminarem com sucesso. O histórico completo fica em `history.json`.
`metric.json` contém somente `test_loss`, `test_accuracy`, `test_balanced_accuracy` e
`test_f1_macro` do modelo final, além de `robustness` quando habilitado. Não contém
rodadas, perdas de treino ou validações locais/centralizadas. Esse arquivo só é criado
ao concluir a avaliação final; execuções interrompidas mantêm apenas o histórico disponível.

## Artefatos e cache de imagens sintéticas

```text
/output/<assinatura>/
  client_000/
    synthetic.npz          # images uint8 NHW/NHWC, labels int64 N
  client_001/...
  runs/<execucao>/
    config.json
    history.json          # histórico completo por rodada
    metric.json           # avaliação final limpa e com ruído, se habilitado
    classifier.pt
```

A assinatura inclui SHA-256 do NPZ, modo de treino, parâmetros de particionamento e código do pipeline.
No modo sintético, inclui também os parâmetros e código do gerador.
O cache diferencia DP ativada/desativada e os parâmetros de privacidade.
Mudanças nesses itens criam outro cache. Alterar rodadas ou LR da CNN reutiliza as mesmas imagens.
Cada cliente mantém apenas `synthetic.npz`. Embeddings, CVAE, difusão e seus históricos
ficam em memória durante a preparação, sem arquivos auxiliares nem checkpoints locais.
Se a execução cair antes de concluir o cache, o cliente extrai os embeddings e treina
os geradores novamente. Se o cache estiver completo, as rodadas seguintes o reutilizam.

Cada execução federada salva somente `config.json`, `history.json`, `metric.json` e `classifier.pt`.
`artefatos.py` protege essas gravações e o cache sintético contra escritas parciais;
os temporários são removidos ao terminar. Não execute duas simulações simultâneas
sobre a mesma assinatura. O treinamento centralizado mantém seus arquivos originais.

As interfaces Flower seguem a [documentação da versão 1.18](https://flower.ai/docs/framework/1.18/en/tutorial-series-get-started-with-flower-pytorch.html).

## Verificação local

```bash
python3 -m unittest discover -s tests -v
```

Os testes desta pasta usam dados artificiais e substituem somente o extrator DINOv2,
sem baixar pesos. Exercitam treino real de CVAE/MLP em CPU, contagens por classe,
reutilização e validação dos caches, os quatro modos de treino e duas rodadas do
servidor FedAvg com avaliações locais/centralizadas e checkpoint recarregável.
O transporte Ray não faz parte desse teste. Qualidade exige executar o experimento
MedMNIST no Flautim; os testes verificam o funcionamento do pipeline.

O particionamento permanece em `federado_dados.py`, chamado por `client.py` através de
`load_client_partition()`, que solicita diretamente `partitioner.load_partition(cid)`.
Nesta simulação o NPZ real é compartilhado e cada processo reproduz a divisão usando a
mesma seed; apenas sua partição é passada ao gerador. Isso ainda não
constitui armazenamento isolado de dados em máquinas diferentes. O servidor não prepara geradores.
