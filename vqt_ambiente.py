import pennylane as qml
from matplotlib import pyplot as plt
import numpy as np
from numpy import array
import pandas as pd
import scipy
from scipy.linalg import logm
from scipy.optimize import minimize
from scipy.special import expit, xlogy
import networkx as nx
import seaborn
import itertools

np.random.seed(42)

# ==================================================
# 1. GRAFO DE INTERAÇÃO
# ==================================================

interaction_graph = nx.cycle_graph(2)

plt.figure()
nx.draw(interaction_graph, with_labels=True)
plt.show()

# ==================================================
# 2. CONSTRUÇÃO DO HAMILTONIANO
# ==================================================

def create_hamiltonian_matrix(n, graph):

    matrix = np.zeros((2 ** n, 2 ** n))

    for i in graph.edges:

        x = y = z = 1

        for j in range(0, n):

            if j == i[0] or j == i[1]:

                x = np.kron(x, qml.matrix(qml.PauliX(0)))
                y = np.kron(y, qml.matrix(qml.PauliY(0)))
                z = np.kron(z, qml.matrix(qml.PauliZ(0)))

            else:

                x = np.kron(x, np.identity(2))
                y = np.kron(y, np.identity(2))
                z = np.kron(z, np.identity(2))

        matrix = 1/2 * np.add(
            matrix, np.add(x, np.add(y, z))
        )

    return matrix


ham_matrix = create_hamiltonian_matrix(
    2, interaction_graph
)

print("Hamiltoniano:")
print(ham_matrix)

print("\nAutovalores:")
print(np.linalg.eigvalsh(ham_matrix))


# Representação visual do Hamiltoniano

label1 = np.array([
    ['1/2', '0', '0', '0'],
    ['0', '-1/2', '1', '0'],
    ['0', '1', '-1/2', '0'],
    ['0', '0', '0', '1/2']
])

plt.figure()

seaborn.heatmap(
    ham_matrix.real,
    annot=label1,
    linewidths=5,
    fmt='',
    annot_kws={
        'size': 17,
        'fontweight': 'bold',
        'fontname': 'arial'
    }
)

plt.title("Hamiltoniano adimensional")
plt.xticks([])
plt.yticks([])
plt.show()


# ==================================================
# 3. DISTRIBUIÇÃO DE PROBABILIDADES
# ==================================================

def sigmoid(x):

    return expit(x)


def prob_dist(params):

    return np.vstack([
        sigmoid(params),
        1 - sigmoid(params)
    ]).T


# ==================================================
# 4. CONSTRUÇÃO DO ANSATZ
# ==================================================

nr_qubits = 2
depth = 2


def single_rotation(phi_params, qubits):

    rotations = ["Z", "Y", "X"]

    for i in range(len(rotations)):

        qml.AngleEmbedding(
            phi_params[i],
            wires=qubits,
            rotation=rotations[i]
        )


dev = qml.device(
    "lightning.qubit",
    wires=nr_qubits
)


# ==================================================
# 5. CIRCUITO QUÂNTICO PARA ENERGIA
# ==================================================
def quantum_circuit(
    rotation_params,
    coupling_params,
    sample=None
):

    qml.BasisState(
        np.array(sample),
        wires=range(nr_qubits)
    )

    for i in range(depth):

        single_rotation(
            rotation_params[i],
            range(nr_qubits)
        )

        qml.CRX(
            coupling_params[i][1],
            wires=range(nr_qubits)
        )

    return qml.expval(
        qml.Hermitian(
            ham_matrix,
            wires=range(nr_qubits)
        )
    )


qnode = qml.QNode(
    quantum_circuit,
    dev,
    interface="autograd"
)


# ==================================================
# 6. CIRCUITO PARA OBTER O VETOR DE ESTADO
# ==================================================

@qml.qnode(dev)
def quantum_state(
    rotation_params,
    coupling_params,
    sample=None
):

    qml.BasisState(
        np.array(sample),
        wires=range(nr_qubits)
    )

    for i in range(depth):

        single_rotation(
            rotation_params[i],
            range(nr_qubits)
        )

        qml.CRX(
            coupling_params[i][1],
            wires=range(nr_qubits)
        )

    return qml.state()


# ==================================================
# 7. CÁLCULO DA ENTROPIA
# ==================================================

def calculate_entropy(distribution):

    total_entropy = 0

    for d in distribution:

        total_entropy += (
            -xlogy(d[0], d[0])
            -xlogy(d[1], d[1])
        )

    return total_entropy


# ==================================================
# 8. ORGANIZAÇÃO DOS PARÂMETROS
# ==================================================

def convert_list(params):

    dist_params = params[0:nr_qubits]

    ansatz_params_1 = params[
        nr_qubits:((depth + 1) * nr_qubits)
    ]

    ansatz_params_2 = params[
        ((depth + 1) * nr_qubits):
    ]

    coupling = np.split(
        ansatz_params_1, depth
    )

    split = np.split(
        ansatz_params_2, depth
    )

    rotation = []

    for s in split:

        rotation.append(np.split(s, 3))

    ansatz_params = [rotation, coupling]

    return [dist_params, ansatz_params]


# ==================================================
# 9. FUNÇÃO DE CUSTO
# ==================================================

def exact_cost(params):

    global iterations, beta

    parameters = convert_list(params)

    dist_params = parameters[0]
    ansatz_params = parameters[1]

    distribution = prob_dist(dist_params)

    combos = itertools.product(
        [0, 1],
        repeat=nr_qubits
    )

    s = [list(c) for c in combos]

    cost = 0

    for i in s:

        result = qnode(
            ansatz_params[0],
            ansatz_params[1],
            sample=i
        )

        for j in range(len(i)):

            result = (
                result * distribution[j][i[j]]
            )

        cost += result

    entropy = calculate_entropy(distribution)

    final_cost = beta * cost - entropy

    final_cost_scalar = float(final_cost)

    return final_cost_scalar

    # ==================================================
# 10. ACOMPANHAMENTO DA OTIMIZAÇÃO
# ==================================================

def cost_execution(params):

    global iterations

    cost = exact_cost(params)

    if iterations % 50 == 0:

        print(
            "Cost at Step {}: {}".format(
                iterations, cost
            )
        )

    iterations += 1

    return cost


# ==================================================
# 11. PARÂMETROS INICIAIS
# ==================================================

nr_qubits = 2
depth = 2

number = nr_qubits * (1 + depth * 4)

params = [
    np.random.randint(-300, 300) / 100
    for i in range(int(number))
]

params = np.array(params)

res = convert_list(params)

print("\nParâmetros iniciais:")
print(params)


# ==================================================
# 12. TEMPERATURA E BETA CORRIGIDO
# ==================================================

Temp = np.linspace(20, 350, 100)

J_original = 374.10
alpha = 0.851260

J_corrigido = alpha * J_original
beta_values = J_corrigido / Temp

iterations = 0
out_params_dict = {}
# ==================================================
# 13. OTIMIZAÇÃO
# ==================================================

for indice, beta in enumerate(beta_values):

    print("\n--------------------------------")
    print(f"Temperatura: {Temp[indice]:.4f} K")
    print(f"Beta: {beta:.6f}")
    print(f"Simulação: {indice + 1}/100")
    print("--------------------------------")

    out = minimize(
        cost_execution,
        x0=params,
        method="COBYLA",
        options={"maxiter": 1600}
    )

    out_params = out["x"]

    out_params_dict[beta] = out_params

    print("Custo final:", out.fun)
    print("Convergência:", out.success)


# Salvar os parâmetros otimizados

np.save(
    "parametros_ambiente_comparacao.npy",
    out_params_dict
)

# ==================================================
# 14. PREPARAÇÃO DA MATRIZ DENSIDADE
# ==================================================

def prepare_state(params, device):

    final_density_matrix = np.zeros(
        (2 ** nr_qubits, 2 ** nr_qubits),
        dtype=complex
    )

    parameters = convert_list(params)

    dist_params = parameters[0]
    unitary_params = parameters[1]

    distribution = prob_dist(dist_params)

    combos = itertools.product(
        [0, 1],
        repeat=nr_qubits
    )

    s = [list(c) for c in combos]

    for i in s:

        state = quantum_state(
            unitary_params[0],
            unitary_params[1],
            sample=i
        )

        for j in range(len(i)):

            state = (
                np.sqrt(distribution[j][i[j]])
                * state
            )

        final_density_matrix = np.add(
            final_density_matrix,
            np.outer(state, np.conj(state))
        )

    return final_density_matrix

# ==================================================
# 15. ARMAZENAMENTO DAS MATRIZES DENSIDADE
# ==================================================

density_matrix_dict = {}

for beta, out_params in out_params_dict.items():

    prep_density_matrix = prepare_state(
        out_params, dev
    )

    density_matrix_dict[beta] = prep_density_matrix


# ==================================================
# 16. ENTROPIA E SUSCEPTIBILIDADE
# ==================================================

S = []
Chi = []
A = []

for beta, density_matrix in density_matrix_dict.items():

    rho = density_matrix

    # Entropia de von Neumann

    s = -np.trace(rho @ logm(rho))

    S.append(np.real(s))

    # Susceptibilidade normalizada original

    a_11 = np.real(density_matrix[0, 0])

    A.append(a_11)

    chi = 0.81932 * 4 * a_11

    Chi.append(chi)


# ==================================================
# 17. SALVAR RESULTADOS
# ==================================================

dados = pd.DataFrame({

    "Temperatura": Temp,
    "Beta": beta_values,
    "Entropia": S,
    "Susceptibilidade": Chi,
    "A_11": A

})

dados.to_csv(
    "resultados_ambiente_comparacao.csv",
    index=False
)

# ==================================================
# 18. GRÁFICO DA SUSCEPTIBILIDADE
# ==================================================

plt.figure(figsize=(10, 6))

plt.plot(
    Temp,
    Chi,
    color="blue",
    marker="o",
    markersize=3,
    label="Ambiente"
)

plt.xlabel("Temperatura (K)")
plt.ylabel(r"$\chi_M T$ (cm$^3$ K/mol)")
plt.title("Susceptibilidade magnética - Ambiente")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "susceptibilidade_ambiente_comparacao.png",
    dpi=300
)

plt.show()

print("\nSimulação finalizada!")

# ==================================================
# 19. SUSCEPTIBILIDADE MAGNÉTICA TEÓRICA
# ==================================================

g = 2.09
J = J_original

# Temperaturas utilizadas na curva teórica.
Temp_teorica = np.linspace(20, 350, 500)

# Equação de Bleaney-Bowers na convenção adotada.
Chi_teorica = (
    0.75030 * g**2 /
    (3 + np.exp(2 * J / Temp_teorica))
)
# ==================================================
# 20. COMPARAÇÃO VQT, TEORIA E EXPERIMENTO
# ==================================================

# Leitura dos pontos extraídos pelo WebPlotDigitizer.
dados_exp = pd.read_csv(
    "Ambiente.csv",  # ALTERAR arquivo conforme a pressão.
    sep=";",         # Separador das colunas.
    decimal=",",     # Separador decimal.
    header=None,     # Arquivo sem cabeçalho.
    names=["T", "ChiT"],
    skipinitialspace=True
)

plt.figure(figsize=(10, 6))

# Curva obtida pelo VQT.
plt.plot(
    Temp,
    Chi,
    color="blue",
    linestyle="None",  # Não conecta os pontos.
    marker="o",
    markersize=3,
    label="VQT"
)

# Curva teórica da susceptibilidade magnética.
plt.plot(
    Temp_teorica,
    Chi_teorica,
    color="blue",  # ALTERAR conforme a pressão.
    linestyle="-",
    linewidth=2,
    label="Teórico"
)

# Pontos experimentais extraídos do artigo.
plt.scatter(
    dados_exp["T"],
    dados_exp["ChiT"],
    color="blue",  # ALTERAR conforme a pressão.
    marker="+",
    s=40,
    label="Experimental"
)

plt.xlabel("Temperatura (K)")
plt.ylabel(r"$\chi_M T$ (cm$^3$ K/mol)")

# ALTERAR o título conforme a pressão.
plt.title("Susceptibilidade magnética - Ambiente")

# Mesma escala para comparar as quatro pressões.
plt.xlim(20, 350)
plt.ylim(-0.02, 0.45)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# ALTERAR o nome para não sobrescrever os gráficos.
plt.savefig(
    "Comparacao_ambiente.png",
    dpi=300
)

plt.show()