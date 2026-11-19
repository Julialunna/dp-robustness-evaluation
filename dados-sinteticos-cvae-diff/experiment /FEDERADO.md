# FedAvg com dados reais ou CVAE + difusão local (sem DP)

O modo sintético usa `cvae.py` e `difusao.py` originais, sem modificar seu treinamento. `client.py` implementa `NumPyClient`/`ClientApp`;
`server.py` implementa `ServerApp` com FedAvg, inspirado em `dp-robustness-evaluation`.
Somente a CNN classificadora é agregada. CVAE e difusão são independentes em cada cliente.
A simulação representa clientes na mesma máquina; não é uma implantação em máquinas remotas.

## FedAvg somente com dados reais

A configuração atual de `experiment ` usa `"use_synthetic": false` e 5 clientes.
Para rodar somente com dados reais, execute `python3 federado.py`
nessa pasta: cada cliente treina a CNN diretamente em sua partição real do split `train`,
sem carregar o DINOv2, extrair embeddings, treinar CVAE/difusão ou criar `synthetic.npz`.
O particionamento, FedAvg, hiperparâmetros da CNN e avaliações reais em `val`/`test`
seguem o mesmo fluxo. A ponderação usa o número de imagens reais de cada cliente.

Para voltar ao fluxo sintético descrito abaixo, altere para `"use_synthetic": true`.
Configurações antigas sem esse campo mantêm o comportamento sintético.
Os modos usam diretórios de assinatura distintos; no modo real, parâmetros de `generator`
são ignorados e podem ser omitidos. O modo real salva apenas os artefatos da execução em
`<output>/<assinatura>/runs/<execucao>/`: `config.json`, `metrics.json` e `classifier.pt`.

## Execução

Use Python 3.11 em um ambiente virtual e instale `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
python3 federado.py
```

No Flautim, envie o pacote atualizado `cvae-diff-federado.zip`, com os arquivos
diretamente na raiz do ZIP. Ele usa a configuração de `experiment ` (nome com espaço
no final), que grava os resultados em `/output`. A configuração da raiz do projeto
mantém a saída local em `artifacts/federado`. Submeta um novo job com os arquivos
atualizados; mudanças locais não alteram o código de um job já iniciado.

Cada execução inicia o Flower. Na primeira chamada de treino de cada cliente selecionado,
o próprio cliente obtém sua partição e treina CVAE + difusão para criar seu cache, se ele
ainda não existir. Nas chamadas seguintes, inclusive quando o Flower recria o cliente,
o cache em disco é reutilizado. Clientes não selecionados ainda não geram imagens.
Não há DP em nenhum dos dois estágios.

Os dados reais são lidos diretamente do NPZ com `np.load`, sem conversão nem cache auxiliar.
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
| `use_synthetic` | `false`: CNN com treino real; `true`: gera e usa imagens sintéticas locais. Se omitido, usa `true` |
| `rounds`, `fraction_fit`, `local_epochs` | Rodadas, participação e épocas da CNN |
| `batch_size`, `classifier_lr`, `classifier_width` | Hiperparâmetros da CNN |
| `device` | `auto` escolhe CUDA se disponível, senão CPU; aceita dispositivo explícito |
| `client_cpus`, `client_gpus` | Recursos Ray por cliente durante o Flower |
| `max_parallel_clients` | Máximo de clientes simultâneos; padrão 1 para reduzir o uso de RAM |
| `generator` | Backbone, CVAE, U-Net, treino, validação e amostragem |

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

No modo sintético, antes de iniciar o Flower, `federado.py` carrega o backbone em CPU para preparar o cache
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

Cada gerador separa `generator.validation_fraction` dos dados locais por classe para selecionar
o CVAE e acompanhar a difusão. Pelo menos um exemplo de cada classe fica no treino. Classes
com um único exemplo ficam integralmente no treino. O fluxo pressupõe dados locais
suficientes para formar uma validação não vazia. O CVAE seleciona a menor perda de
validação e a difusão usa o EMA final. A contagem sintética usa a partição local
completa, incluindo seu holdout: 10 rótulos A e 7 B produzem exatamente 10 imagens A e 7 B.
Classes ausentes não são geradas. Não há balanceamento nem mistura com imagens reais na CNN.
O treinamento segue os módulos originais: o CVAE usa amostragem aleatória na validação e
a difusão descarta o último lote incompleto quando já há lotes completos. O embaralhamento
dos rótulos na geração muda somente a ordem das classes.

FedAvg pondera pelo número de sintéticos, igual ao tamanho real da partição. A CNN usa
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
`metrics.json` inclui `train_loss` ponderada, número de clientes e falhas por rodada,
além de `val_loss`, `val_accuracy`, `val_balanced_accuracy`, `val_f1_macro` e, ao final,
`test_loss`, `test_accuracy`, `test_balanced_accuracy`, `test_f1_macro`.
O campo `client_validation` de cada rodada contém entradas `client_000`, `client_001`, etc.,
cada uma com `num_examples`, `loss`, `accuracy`, `balanced_accuracy` e `f1_macro`.
Os estados são `initial`, `trained`, `completed` ou `failed`. Uma falha de treino ou avaliação
de cliente, ou rodada sem resultados, interrompe o experimento e registra `failed`.
O teste centralizado e o checkpoint final só são produzidos após as avaliações locais
da última rodada terminarem com sucesso. Tudo fica no mesmo `metrics.json`.

## Artefatos e cache

```text
artifacts/federado/<assinatura>/
  client_000/
    synthetic.npz          # images uint8 NHW/NHWC, labels int64 N
  client_001/...
  runs/<execucao>/
    config.json
    metrics.json
    classifier.pt
```

A assinatura inclui SHA-256 do NPZ, modo de treino, parâmetros de particionamento e código do pipeline.
No modo sintético, inclui também os parâmetros e código do gerador.
Mudanças nesses itens criam outro cache. Alterar rodadas ou LR da CNN reutiliza as mesmas imagens.
Cada cliente mantém apenas `synthetic.npz`. Embeddings, CVAE, difusão e seus históricos
ficam em memória durante a preparação, sem arquivos auxiliares nem checkpoints locais.
Se a execução cair antes de concluir o cache, o cliente extrai os embeddings e treina
os geradores novamente. Se o cache estiver completo, as rodadas seguintes o reutilizam.

Cada execução federada salva somente `config.json`, `metrics.json` e `classifier.pt`.
`artefatos.py` protege essas gravações e o cache sintético contra escritas parciais;
os temporários são removidos ao terminar. Não execute duas simulações simultâneas
sobre a mesma assinatura. O treinamento centralizado mantém seus arquivos originais.

As interfaces Flower seguem a [documentação da versão 1.18](https://flower.ai/docs/framework/1.18/en/tutorial-series-get-started-with-flower-pytorch.html).

## Verificação local

```bash
python3 -m unittest discover -s tests -v
```

Os testes usam imagens artificiais e embeddings pequenos, sem download de DINOv2: treinam
CVAE/difusão, verificam contagens, cache, partições e treino/avaliação
Flower. Há regressões para leitura de NPZ com imagens 224x224, subamostragem, gravações interrompidas no fluxo federado, falhas nas rodadas e métricas
persistidas. A simulação Ray foi também exercitada com dois clientes e uma rodada sobre caches
artificiais. Isso valida integração; qualidade de imagens exige um experimento MedMNIST real.

O particionamento permanece em `federado_dados.py`, chamado por `client.py` através de
`load_client_partition()`, que solicita diretamente `partitioner.load_partition(cid)`.
Nesta simulação o NPZ real é compartilhado e cada processo reproduz a divisão usando a
mesma seed; apenas sua partição é passada ao gerador. Isso ainda não
constitui armazenamento isolado de dados em máquinas diferentes. O servidor não prepara geradores.
