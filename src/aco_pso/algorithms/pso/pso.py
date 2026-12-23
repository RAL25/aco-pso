"""Implementação refatorada e corrigida do algoritmo Particle Swarm Optimization (PSO).

Correções da Etapa 3:
- Aleatoriedade isolada via `random.Random(seed)` sem alterar o estado global.
- Fatores `r1` e `r2` independentes por dimensão.
- Aplicação consistente do coeficiente de constrição de Clerc ou estratégias de inércia
  (`constant`, `linear_decay`, `exponential_decay`, `clerc`).
- Controle de limites de posição e velocidade (`v_max_ratio`).
- Tratamento explícito de variáveis contínuas e discretas com cache de avaliações.
- Critérios de parada configuráveis (`max_iterations` e `stagnation_limit`).
- Registro da curva de convergência e da diversidade normalizada do enxame.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import math
import random
import time
from typing import Any

from aco_pso.algorithms.pso.particle import (
    DEFAULT_ACO_SEARCH_SPACE,
    Particula,
    ParticulaClassica,
    Particle,
    VariableSpec,
)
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


VALID_INERTIA_STRATEGIES = ("clerc", "linear_decay", "exponential_decay", "constant")


@dataclass
class PSOConfig:
    """Configuração externa completa do PSO."""

    num_particles: int = 12
    max_iterations: int = 15
    stagnation_limit: int | None = 6
    tolerance: float = 1e-6
    inertia_strategy: str = "linear_decay"
    w_start: float = 0.9
    w_end: float = 0.4
    w_decay: float = 0.95
    c1: float = 2.05
    c2: float = 2.05
    chi: float = 0.7298
    v_max_ratio: float = 0.25
    init_strategy: str = "hybrid"
    use_cache: bool = True
    seed: int | None = None

    def validate(self) -> None:
        if self.num_particles < 2:
            raise ValueError("num_particles deve ser >= 2.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations deve ser >= 1.")
        if self.stagnation_limit is not None and self.stagnation_limit < 1:
            raise ValueError("stagnation_limit deve ser >= 1 ou None.")
        if self.inertia_strategy not in VALID_INERTIA_STRATEGIES:
            raise ValueError(f"inertia_strategy deve ser uma de {VALID_INERTIA_STRATEGIES}.")
        if self.w_start < 0 or self.w_end < 0:
            raise ValueError("Pesos de inércia devem ser >= 0.")
        if self.c1 < 0 or self.c2 < 0:
            raise ValueError("c1 e c2 devem ser >= 0.")
        if self.chi <= 0:
            raise ValueError("chi deve ser > 0.")
        if not (0.0 < self.v_max_ratio <= 1.0):
            raise ValueError("v_max_ratio deve estar em (0, 1].")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PSOConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class PSOResult:
    """Resultado completo de uma execução do PSO."""

    best_position: dict[str, float]
    best_decoded: dict[str, float | int]
    best_fitness: float
    history_best: list[float]
    history_mean: list[float]
    history_diversity: list[float]
    iterations: int
    evaluations: int
    cache_hits: int
    elapsed_time: float
    stopped_by: str
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_swarm_diversity(swarm: list[Particle]) -> float:
    """Calcula a diversidade espacial normalizada do enxame (distância média ao centroide)."""
    if len(swarm) <= 1:
        return 0.0
    vectors = [p.normalized_vector() for p in swarm]
    dim = len(vectors[0])
    centroid = [sum(v[d] for v in vectors) / len(vectors) for d in range(dim)]
    distances = [
        math.sqrt(sum((v[d] - centroid[d]) ** 2 for d in range(dim)))
        for v in vectors
    ]
    return sum(distances) / len(distances)


class ParticleSwarmOptimization:
    """Implementação modular e corrigida do PSO para otimização contínua/mista."""

    def __init__(
        self,
        search_space: tuple[VariableSpec, ...] = DEFAULT_ACO_SEARCH_SPACE,
        config: PSOConfig | None = None,
    ) -> None:
        self.search_space = search_space
        self.config = config or PSOConfig()
        self.config.validate()

    def _initialize_swarm(self, rng: random.Random) -> list[Particle]:
        """Inicializa o enxame usando estratégia híbrida (estratificada + aleatória) ou uniforme."""
        swarm: list[Particle] = []
        n = self.config.num_particles

        if self.config.init_strategy == "hybrid":
            half = n // 2
            # Estratificação independente por dimensão (Latin-like) para evitar correlação artificial
            dim_strata: dict[str, list[float]] = {}
            for spec in self.search_space:
                points = [
                    spec.low + ((i + rng.random()) / max(1, half)) * spec.span
                    for i in range(half)
                ]
                rng.shuffle(points)
                dim_strata[spec.name] = points

            for i in range(n):
                if i < half:
                    pos = {spec.name: dim_strata[spec.name][i] for spec in self.search_space}
                    swarm.append(Particle(self.search_space, rng, initial_position=pos))
                else:
                    swarm.append(Particle(self.search_space, rng))
            return swarm

        return [Particle(self.search_space, rng) for _ in range(n)]

    def _inertia_weight(self, iteration: int) -> float:
        """Retorna o peso de inércia w conforme a estratégia configurada."""
        strategy = self.config.inertia_strategy
        if strategy == "constant":
            return self.config.w_start
        if strategy == "exponential_decay":
            val = self.config.w_start * (self.config.w_decay**iteration)
            return max(self.config.w_end, val)
        if strategy == "linear_decay":
            if self.config.max_iterations <= 1:
                return self.config.w_start
            progress = iteration / (self.config.max_iterations - 1)
            return self.config.w_start - progress * (self.config.w_start - self.config.w_end)
        # 'clerc' utiliza fator de constrição sobre v + cognitivo + social
        return 1.0

    def update_velocity(
        self,
        particle: Particle,
        global_best_position: dict[str, float],
        w: float,
        rng: random.Random,
    ) -> None:
        """Atualiza a velocidade com r1 e r2 independentes por dimensão."""
        use_clerc = self.config.inertia_strategy == "clerc"
        for spec in self.search_space:
            name = spec.name
            r1 = rng.random()
            r2 = rng.random()

            cognitive = self.config.c1 * r1 * (particle.best_position[name] - particle.position[name])
            social = self.config.c2 * r2 * (global_best_position[name] - particle.position[name])

            if use_clerc:
                new_v = self.config.chi * (particle.velocity[name] + cognitive + social)
            else:
                new_v = w * particle.velocity[name] + cognitive + social

            v_max = self.config.v_max_ratio * spec.span
            particle.velocity[name] = limitar(new_v, -v_max, v_max)

    def update_position(self, particle: Particle) -> None:
        """Atualiza a posição da partícula respeitando os limites e amortecendo bordas."""
        for spec in self.search_space:
            name = spec.name
            raw_pos = particle.position[name] + particle.velocity[name]
            clamped = spec.clamp(raw_pos)
            if clamped != raw_pos:
                # Amortece velocidade ao colidir com a fronteira do domínio
                particle.velocity[name] *= -0.5
            particle.position[name] = clamped

    def optimize(
        self,
        objective: Callable[[dict[str, float | int]], float],
        *,
        seed: int | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> PSOResult:
        """Executa o PSO minimizando a função objetivo com RNG isolado e cache."""
        effective_seed = seed if seed is not None else self.config.seed
        rng = random.Random(effective_seed)

        swarm = self._initialize_swarm(rng)
        gbest_position: dict[str, float] = dict(swarm[0].position)
        gbest_decoded: dict[str, float | int] = swarm[0].decoded_position()
        gbest_fitness = float("inf")

        history_best: list[float] = []
        history_mean: list[float] = []
        history_diversity: list[float] = []

        eval_cache: dict[tuple[tuple[str, float | int], ...], float] = {}
        evaluations = 0
        cache_hits = 0
        stagnation_counter = 0
        iteration = 0
        stopped_by = "max_iterations"
        start_time = time.perf_counter()

        while iteration < self.config.max_iterations:
            if should_stop is not None and should_stop():
                stopped_by = "cancelled"
                break

            if (
                self.config.stagnation_limit is not None
                and stagnation_counter >= self.config.stagnation_limit
            ):
                stopped_by = "stagnation"
                break

            improved_this_iter = False
            iter_fitnesses: list[float] = []

            for particle in swarm:
                if should_stop is not None and should_stop():
                    stopped_by = "cancelled"
                    break

                key = particle.cache_key()
                if self.config.use_cache and key in eval_cache:
                    fitness = eval_cache[key]
                    cache_hits += 1
                else:
                    decoded = particle.decoded_position()
                    fitness = float(objective(decoded))
                    evaluations += 1
                    if self.config.use_cache:
                        eval_cache[key] = fitness

                particle.fitness = fitness
                iter_fitnesses.append(fitness)
                particle.update_pbest()

                if fitness + self.config.tolerance < gbest_fitness:
                    gbest_fitness = fitness
                    gbest_position = dict(particle.position)
                    gbest_decoded = particle.decoded_position()
                    improved_this_iter = True
                elif fitness < gbest_fitness:
                    gbest_fitness = fitness
                    gbest_position = dict(particle.position)
                    gbest_decoded = particle.decoded_position()

            if stopped_by == "cancelled":
                break

            if improved_this_iter:
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            diversity = compute_swarm_diversity(swarm)
            mean_fitness = sum(iter_fitnesses) / len(iter_fitnesses) if iter_fitnesses else float("inf")
            history_best.append(gbest_fitness)
            history_mean.append(mean_fitness)
            history_diversity.append(diversity)

            w = self._inertia_weight(iteration)
            for particle in swarm:
                self.update_velocity(particle, gbest_position, w, rng)
                self.update_position(particle)

            iteration += 1

            if on_progress is not None:
                on_progress(
                    {
                        "phase": "pso",
                        "iteration": iteration,
                        "max_iterations": self.config.max_iterations,
                        "best_fitness": gbest_fitness,
                        "mean_fitness": mean_fitness,
                        "diversity": diversity,
                        "best_params": dict(gbest_decoded),
                        "stagnation_counter": stagnation_counter,
                        "evaluations": evaluations,
                        "cache_hits": cache_hits,
                        "elapsed_time": time.perf_counter() - start_time,
                    }
                )

        elapsed_time = time.perf_counter() - start_time
        return PSOResult(
            best_position=gbest_position,
            best_decoded=gbest_decoded,
            best_fitness=gbest_fitness,
            history_best=history_best,
            history_mean=history_mean,
            history_diversity=history_diversity,
            iterations=iteration,
            evaluations=evaluations,
            cache_hits=cache_hits,
            elapsed_time=elapsed_time,
            stopped_by=stopped_by,
            config={**self.config.to_dict(), "seed": effective_seed},
        )


# ============================================================
# Funções legadas preservadas para compatibilidade (Etapa 1)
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
    if particula.fitness < particula.best_fitness:
        particula.best_fitness = particula.fitness
        particula.best_alpha = particula.alpha
        particula.best_beta = particula.beta
        particula.best_rho = particula.rho
        particula.best_q = particula.q
        particula.best_na = particula.na


def atualizar_melhor_global(particula: Particula, melhor_global: dict) -> None:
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


def criar_enxame_classico(num_particulas: int = NUM_PARTICULAS) -> list[ParticulaClassica]:
    return [ParticulaClassica() for _ in range(num_particulas)]


def inicializar_melhor_global_classico() -> dict:
    return {
        "alpha": None,
        "beta": None,
        "rho": None,
        "q": None,
        "fitness": float("inf"),
    }


def atualizar_melhor_pessoal_classico(particula: ParticulaClassica) -> None:
    if particula.fitness < particula.best_fitness:
        particula.best_fitness = particula.fitness
        particula.best_alpha = particula.alpha
        particula.best_beta = particula.beta
        particula.best_rho = particula.rho
        particula.best_q = particula.q


def atualizar_melhor_global_classico(particula: ParticulaClassica, melhor_global: dict) -> None:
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
