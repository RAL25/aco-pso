"""Implementação do algoritmo Particle Swarm Optimization (PSO).

Preserva:
- PSO 5D com constrição de Clerc e decaimento de inércia (program-modificado2.py).
- PSO 4D clássico com inércia constante (program.py / program-modificado1.py).
"""

from collections.abc import Callable
import random
import time

from aco_pso.algorithms.pso.particle import Particula, ParticulaClassica
from aco_pso.utils.config import (
    ALPHA_BOUNDS,
    BETA_BOUNDS,
    C1,
    C1_CLASSICO,
    C2,
    C2_CLASSICO,
    CHI,
    NA_BOUNDS,
    NUM_PARTICULAS,
    PSO_CLASSICO_ITERACOES,
    PSO_ITERACOES,
    Q_BOUNDS,
    RHO_BOUNDS,
    W_CLASSICO,
    W_DECAIMENTO,
    W_INICIAL,
)
from aco_pso.utils.math_helpers import limitar


# ============================================================
# PSO 5D (Clerc + decaimento de inércia — program-modificado2.py)
# ============================================================
def criar_enxame(num_particulas: int = NUM_PARTICULAS) -> list[Particula]:
    """Cria o enxame 5D com inicialização mista (estratificada + aleatória)."""
    enxame = []
    metade = num_particulas // 2
    for i in range(num_particulas):
        particula = Particula()
        if i < metade:
            percentual = i / (metade - 1) if metade > 1 else 0.5
            particula.alpha = ALPHA_BOUNDS[0] + percentual * (ALPHA_BOUNDS[1] - ALPHA_BOUNDS[0])
            particula.beta = BETA_BOUNDS[0] + percentual * (BETA_BOUNDS[1] - BETA_BOUNDS[0])
            particula.rho = RHO_BOUNDS[0] + percentual * (RHO_BOUNDS[1] - RHO_BOUNDS[0])
            particula.q = Q_BOUNDS[0] + percentual * (Q_BOUNDS[1] - Q_BOUNDS[0])
            particula.na = NA_BOUNDS[0] + percentual * (NA_BOUNDS[1] - NA_BOUNDS[0])

            particula.best_alpha = particula.alpha
            particula.best_beta = particula.beta
            particula.best_rho = particula.rho
            particula.best_q = particula.q
            particula.best_na = particula.na

        enxame.append(particula)
    return enxame


def inicializar_melhor_global() -> dict:
    """Inicializa o dicionário do melhor global (gbest) 5D."""
    return {
        "alpha": 0.0,
        "beta": 0.0,
        "rho": 0.0,
        "q": 0.0,
        "na": 0.0,
        "fitness": float("inf"),
        "historico": [],
    }


def atualizar_melhor_pessoal(particula: Particula) -> None:
    """Atualiza pbest caso o fitness atual da partícula seja menor."""
    if particula.fitness < particula.best_fitness:
        particula.best_fitness = particula.fitness
        particula.best_alpha = particula.alpha
        particula.best_beta = particula.beta
        particula.best_rho = particula.rho
        particula.best_q = particula.q
        particula.best_na = particula.na


def atualizar_melhor_global(particula: Particula, melhor_global: dict) -> None:
    """Atualiza gbest caso o fitness atual da partícula seja o menor global."""
    if particula.fitness < melhor_global["fitness"]:
        melhor_global["fitness"] = particula.fitness
        melhor_global["alpha"] = particula.alpha
        melhor_global["beta"] = particula.beta
        melhor_global["rho"] = particula.rho
        melhor_global["q"] = particula.q
        melhor_global["na"] = particula.na


def atualizar_velocidade(
    particula: Particula,
    melhor_global: dict,
    w_atual: float,
    *,
    c1: float = C1,
    c2: float = C2,
    chi: float = CHI,
) -> None:
    """Atualiza as velocidades da partícula 5D com fator de constrição de Clerc."""
    r1 = random.random()
    r2 = random.random()

    particula.v_alpha = chi * (
        w_atual * particula.v_alpha
        + c1 * r1 * (particula.best_alpha - particula.alpha)
        + c2 * r2 * (melhor_global["alpha"] - particula.alpha)
    )
    particula.v_beta = chi * (
        w_atual * particula.v_beta
        + c1 * r1 * (particula.best_beta - particula.beta)
        + c2 * r2 * (melhor_global["beta"] - particula.beta)
    )
    particula.v_rho = chi * (
        w_atual * particula.v_rho
        + c1 * r1 * (particula.best_rho - particula.rho)
        + c2 * r2 * (melhor_global["rho"] - particula.rho)
    )
    particula.v_q = chi * (
        w_atual * particula.v_q
        + c1 * r1 * (particula.best_q - particula.q)
        + c2 * r2 * (melhor_global["q"] - particula.q)
    )
    particula.v_na = chi * (
        w_atual * particula.v_na
        + c1 * r1 * (particula.best_na - particula.na)
        + c2 * r2 * (melhor_global["na"] - particula.na)
    )


def atualizar_posicao(particula: Particula) -> None:
    """Atualiza a posição da partícula 5D respeitando os limites das variáveis."""
    particula.alpha = limitar(particula.alpha + particula.v_alpha, *ALPHA_BOUNDS)
    particula.beta = limitar(particula.beta + particula.v_beta, *BETA_BOUNDS)
    particula.rho = limitar(particula.rho + particula.v_rho, *RHO_BOUNDS)
    particula.q = limitar(particula.q + particula.v_q, *Q_BOUNDS)
    particula.na = limitar(particula.na + particula.v_na, *NA_BOUNDS)


def executar_pso(
    avaliador: Callable[[Particula], float],
    *,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_ITERACOES,
    w_inicial: float = W_INICIAL,
    w_decaimento: float = W_DECAIMENTO,
    c1: float = C1,
    c2: float = C2,
    chi: float = CHI,
    descricao: str = "",
) -> dict:
    """Executa o loop principal do PSO 5D usando a função avaliadora fornecida."""
    enxame = criar_enxame(num_particulas=num_particulas)
    melhor_global = inicializar_melhor_global()
    historico_fitness = []
    w_atual = w_inicial

    sufixo = f" para {descricao}" if descricao else ""
    print(f"Iniciando Otimização dos Parâmetros via PSO ({pso_iteracoes} iterações){sufixo}...")

    for iteracao in range(pso_iteracoes):
        tempo_inicio_iteracao = time.time()

        for particula in enxame:
            avaliador(particula)
            atualizar_melhor_pessoal(particula)
            atualizar_melhor_global(particula, melhor_global)

        for particula in enxame:
            atualizar_velocidade(particula, melhor_global, w_atual, c1=c1, c2=c2, chi=chi)
            atualizar_posicao(particula)

        historico_fitness.append(melhor_global["fitness"])
        w_atual = w_atual * w_decaimento
        duracao = time.time() - tempo_inicio_iteracao

        print(
            f"  > Geração {iteracao + 1:03d}/{pso_iteracoes} | "
            f"Melhor Fitness: {melhor_global['fitness']:.2f} | "
            f"Tempo: {duracao:.2f}s"
        )

    melhor_global["historico"] = historico_fitness
    return melhor_global


# ============================================================
# PSO 4D Clássico (program.py / program-modificado1.py)
# ============================================================
def criar_enxame_classico(num_particulas: int = NUM_PARTICULAS) -> list[ParticulaClassica]:
    """Cria o enxame clássico 4D."""
    return [ParticulaClassica() for _ in range(num_particulas)]


def inicializar_melhor_global_classico() -> dict:
    """Inicializa o dicionário do melhor global (gbest) 4D."""
    return {
        "alpha": None,
        "beta": None,
        "rho": None,
        "q": None,
        "fitness": float("inf"),
    }


def atualizar_melhor_pessoal_classico(particula: ParticulaClassica) -> None:
    """Atualiza pbest da partícula clássica 4D."""
    if particula.fitness < particula.best_fitness:
        particula.best_fitness = particula.fitness
        particula.best_alpha = particula.alpha
        particula.best_beta = particula.beta
        particula.best_rho = particula.rho
        particula.best_q = particula.q


def atualizar_melhor_global_classico(
    particula: ParticulaClassica,
    melhor_global: dict,
) -> None:
    """Atualiza gbest da partícula clássica 4D."""
    if particula.fitness < melhor_global["fitness"]:
        melhor_global["fitness"] = particula.fitness
        melhor_global["alpha"] = particula.alpha
        melhor_global["beta"] = particula.beta
        melhor_global["rho"] = particula.rho
        melhor_global["q"] = particula.q


def atualizar_velocidade_classica(
    particula: ParticulaClassica,
    melhor_global: dict,
    *,
    w: float = W_CLASSICO,
    c1: float = C1_CLASSICO,
    c2: float = C2_CLASSICO,
) -> None:
    """Atualiza a velocidade da partícula 4D clássica com r1/r2 por dimensão."""
    r1 = random.random()
    r2 = random.random()
    particula.v_alpha = (
        w * particula.v_alpha
        + c1 * r1 * (particula.best_alpha - particula.alpha)
        + c2 * r2 * (melhor_global["alpha"] - particula.alpha)
    )

    r1 = random.random()
    r2 = random.random()
    particula.v_beta = (
        w * particula.v_beta
        + c1 * r1 * (particula.best_beta - particula.beta)
        + c2 * r2 * (melhor_global["beta"] - particula.beta)
    )

    r1 = random.random()
    r2 = random.random()
    particula.v_rho = (
        w * particula.v_rho
        + c1 * r1 * (particula.best_rho - particula.rho)
        + c2 * r2 * (melhor_global["rho"] - particula.rho)
    )

    r1 = random.random()
    r2 = random.random()
    particula.v_q = (
        w * particula.v_q
        + c1 * r1 * (particula.best_q - particula.q)
        + c2 * r2 * (melhor_global["q"] - particula.q)
    )


def atualizar_posicao_classica(particula: ParticulaClassica) -> None:
    """Atualiza a posição da partícula 4D clássica respeitando os limites."""
    particula.alpha = limitar(particula.alpha + particula.v_alpha, *ALPHA_BOUNDS)
    particula.beta = limitar(particula.beta + particula.v_beta, *BETA_BOUNDS)
    particula.rho = limitar(particula.rho + particula.v_rho, *RHO_BOUNDS)
    particula.q = limitar(particula.q + particula.v_q, *Q_BOUNDS)


def executar_pso_classico(
    avaliador: Callable[[ParticulaClassica, int], float],
    *,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_CLASSICO_ITERACOES,
    w: float = W_CLASSICO,
    c1: float = C1_CLASSICO,
    c2: float = C2_CLASSICO,
) -> dict:
    """Executa o loop principal do PSO 4D clássico (program-modificado1.py)."""
    enxame = criar_enxame_classico(num_particulas=num_particulas)
    melhor_global = inicializar_melhor_global_classico()
    historico_fitness = []

    for iteracao in range(pso_iteracoes):
        tempo_inicio_iteracao = time.time()

        for indice, particula in enumerate(enxame):
            avaliador(particula, 1000 + indice)
            atualizar_melhor_pessoal_classico(particula)
            atualizar_melhor_global_classico(particula, melhor_global)

        historico_fitness.append(melhor_global["fitness"])

        for particula in enxame:
            atualizar_velocidade_classica(particula, melhor_global, w=w, c1=c1, c2=c2)
            atualizar_posicao_classica(particula)

        duracao_iteracao = time.time() - tempo_inicio_iteracao
        print(
            f"PSO Iteração {iteracao + 1:02d} | "
            f"Melhor fitness = {melhor_global['fitness']:.2f} | "
            f"Tempo = {duracao_iteracao:.2f}s"
        )

    melhor_global["historico"] = historico_fitness
    return melhor_global
