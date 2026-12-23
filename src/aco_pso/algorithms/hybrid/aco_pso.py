"""Integração híbrida ACO-PSO: otimização de parâmetros do ACO via PSO."""

from aco_pso.algorithms.aco.aco_stagnation import executar_aco, executar_aco_classico
from aco_pso.algorithms.pso.particle import Particula, ParticulaClassica
from aco_pso.algorithms.pso.pso import executar_pso, executar_pso_classico
from aco_pso.utils.config import (
    BETA_MIN_DISCRETO,
    C1,
    C1_CLASSICO,
    C2,
    C2_CLASSICO,
    CHI,
    NA_MIN_DISCRETO,
    NUM_PARTICULAS,
    PSO_CLASSICO_ITERACOES,
    PSO_EXECUCOES_AVALIACAO,
    PSO_ITERACOES,
    PSO_SEED_AVALIACAO,
    W_CLASSICO,
    W_DECAIMENTO,
    W_INICIAL,
)


def avaliar_particula(
    particula: Particula,
    distancias: list[list[float]],
    seed: int = PSO_SEED_AVALIACAO,
    *,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> float:
    """Avalia uma partícula 5D executando o ACO e retornando a distância média."""
    resultados = []
    alpha_exec = particula.alpha
    beta_exec = max(BETA_MIN_DISCRETO, int(round(particula.beta)))
    rho_exec = particula.rho
    q_exec = particula.q
    na_exec = max(NA_MIN_DISCRETO, int(round(particula.na)))

    for i in range(num_execucoes_avaliacao):
        resultado = executar_aco(
            distancias,
            seed + i,
            alpha_exec,
            beta_exec,
            rho_exec,
            q_exec,
            na_exec,
        )
        resultados.append(resultado["melhor_distancia"])

    fitness = sum(resultados) / len(resultados)
    particula.fitness = fitness
    return fitness


def extrair_parametros_otimizados(config_otima: dict) -> dict:
    """Converte a melhor posição do PSO 5D nos parâmetros aplicáveis ao ACO."""
    beta_ot = max(BETA_MIN_DISCRETO, int(round(config_otima["beta"])))
    na_ot = max(NA_MIN_DISCRETO, int(round(config_otima["na"])))
    return {
        "alpha": config_otima["alpha"],
        "beta": beta_ot,
        "rho": config_otima["rho"],
        "q": config_otima["q"],
        "na": na_ot,
    }


def otimizar_parametros_aco_com_pso(
    distancias: list[list[float]],
    n_cidades: int,
    *,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_ITERACOES,
    w_inicial: float = W_INICIAL,
    w_decaimento: float = W_DECAIMENTO,
    c1: float = C1,
    c2: float = C2,
    chi: float = CHI,
    seed_avaliacao: int = PSO_SEED_AVALIACAO,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> dict:
    """Executa o PSO 5D para encontrar a melhor configuração de parâmetros do ACO."""

    def _avaliar(particula: Particula) -> float:
        return avaliar_particula(
            particula,
            distancias,
            seed=seed_avaliacao,
            num_execucoes_avaliacao=num_execucoes_avaliacao,
        )

    return executar_pso(
        _avaliar,
        num_particulas=num_particulas,
        pso_iteracoes=pso_iteracoes,
        w_inicial=w_inicial,
        w_decaimento=w_decaimento,
        c1=c1,
        c2=c2,
        chi=chi,
        descricao=f"{n_cidades} cidades",
    )


# ============================================================
# Integração Clássica 4D (program.py / program-modificado1.py)
# ============================================================
def avaliar_particula_classica(
    particula: ParticulaClassica,
    distancias: list[list[float]],
    seed: int,
    *,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> float:
    """Avalia uma partícula 4D clássica executando o ACO clássico."""
    alpha, beta, rho, q = particula.parametros()
    resultados = []

    for i in range(num_execucoes_avaliacao):
        resultado = executar_aco_classico(
            distancias,
            seed + i,
            alpha,
            beta,
            rho,
            q,
        )
        resultados.append(resultado["melhor_distancia"])

    fitness = sum(resultados) / len(resultados)
    particula.fitness = fitness
    return fitness


def otimizar_parametros_aco_com_pso_classico(
    distancias: list[list[float]],
    *,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_CLASSICO_ITERACOES,
    w: float = W_CLASSICO,
    c1: float = C1_CLASSICO,
    c2: float = C2_CLASSICO,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> dict:
    """Executa o PSO 4D clássico para encontrar parâmetros do ACO clássico."""

    def _avaliar(particula: ParticulaClassica, seed: int) -> float:
        return avaliar_particula_classica(
            particula,
            distancias,
            seed,
            num_execucoes_avaliacao=num_execucoes_avaliacao,
        )

    return executar_pso_classico(
        _avaliar,
        num_particulas=num_particulas,
        pso_iteracoes=pso_iteracoes,
        w=w,
        c1=c1,
        c2=c2,
    )
