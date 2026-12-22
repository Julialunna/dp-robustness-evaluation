python run_experiments.py --config config_federado.json --partitions iid dirichlet --alphas 1 0.5 0.1 --epsilons 3 5 8 --no-include-no-dp --runs 10 --output experiments_cifar10_embeddings


python run_experiments.py --config config_federado.json --partitions dirichlet --alphas 0.5 --epsilons 8 --no-include-no-dp --runs 5 --resume --output ./output

python run_experiments.py --config config_federado.json --partitions dirichlet --alphas 1 0.5 --epsilons 3 5 8 --include-no-dp --exclude alpha_1_epsilon_3 alpha_1_epsilon_5 --runs 10 --resume --output ./output