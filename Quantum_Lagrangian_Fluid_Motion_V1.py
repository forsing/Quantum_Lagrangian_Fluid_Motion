# Quantum_Lagrangian_Fluid_Motion 



# ================================================================
# Quantum_Lagrangian_Fluid_Motion_V1.py
# ================================================================
#
# Quantum Lagrangian Fluid Motion V1
#
# Adaptive Optimal Transport
# Historical Particle Tracking
# Velocity | Acceleration | Direction Reversal
# Coherent Two-Particle Propagation
# Qiskit Four-Path Interference
# Exact Ordered Joint Distribution
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv
import math
import random
import hashlib

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scipy.optimize import linear_sum_assignment

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# ================================================================
# CONFIGURATION
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



N = 39
K = 7

MAX_RUN = 4

PAIR_COUNT = math.comb(N, 2)

TOTAL_COMBINATIONS = math.comb(N, K)

ADDRESS_QUBITS = 10
PATH_QUBITS = 2

TOTAL_QUBITS = (
    ADDRESS_QUBITS
    + PATH_QUBITS
)

ADDRESS_DIMENSION = 1 << ADDRESS_QUBITS
TOTAL_DIMENSION = 1 << TOTAL_QUBITS

TRAIN_RATIO = 0.65
VALIDATION_RATIO = 0.175

POWER_GRID = (
    -1.00,
    -0.50,
    -0.25,
    -0.10,
    -0.05,
    -0.02,
    -0.01,
    0.01,
    0.02,
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
)

BATCH_SIZE = 128

TRANSPORT_STABILIZER = 16.0

TRANSPORT_HISTORY_WEIGHT = 0.85
TRANSPORT_INERTIA_WEIGHT = 0.65

WAVE_STRENGTH = 0.23

EPS = 1.0e-14

DETAILS = False

POSITIONS = np.arange(
    N,
    dtype=np.float64,
)

PAIR_LEFT, PAIR_RIGHT = np.triu_indices(
    N,
    k=1,
)

PAIR_INDEX = np.full(
    (N, N),
    -1,
    dtype=np.int64,
)

PAIR_INDEX[
    PAIR_LEFT,
    PAIR_RIGHT,
] = np.arange(
    PAIR_COUNT,
    dtype=np.int64,
)

PAIR_INDEX[
    PAIR_RIGHT,
    PAIR_LEFT,
] = np.arange(
    PAIR_COUNT,
    dtype=np.int64,
)


# ================================================================
# DATA STRUCTURES
# ================================================================

@dataclass
class ParticleState:

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    reversal: np.ndarray

    relation: np.ndarray

    spatial_scale: float

    velocity_gain: float
    acceleration_gain: float
    reversal_gain: float


@dataclass
class QuantumHistory:

    tracked: np.ndarray
    control: np.ndarray

    observed_edges: np.ndarray

    next_tracked: np.ndarray
    next_control: np.ndarray

    final_particles: ParticleState

    transitions: int


@dataclass
class Calibration:

    power: float
    validation_nll: float


@dataclass
class MapResult:

    combination: tuple
    score: float

    unrestricted: tuple
    unrestricted_score: float

    log_partition: float

    log_probability: float


@dataclass
class FileResult:

    filename: str
    digest: str

    combination: tuple

    edge_scores: np.ndarray

    log_probability: float

    power: float


# ================================================================
# CSV INPUT
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not lines:

        raise ValueError(
            f"Prazan CSV: {path.name}"
        )

    first = lines[0]

    if ";" in first:
        delimiter = ";"

    elif "," in first:
        delimiter = ","

    elif "\t" in first:
        delimiter = "\t"

    else:
        delimiter = None

    rows = []

    for line_number, line in enumerate(
        lines,
        start=1,
    ):

        if delimiter is None:

            fields = line.split()

        else:

            fields = next(
                csv.reader(
                    [line],
                    delimiter=delimiter,
                )
            )

        fields = [
            field.strip()
            for field in fields
        ]

        if len(fields) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Ocekivano je sedam brojeva."
            )

        try:

            values = [
                int(field)
                for field in fields
            ]

        except ValueError as exc:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Neispravan celobrojni podatak."
            ) from exc

        if len(set(values)) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Duplirani brojevi."
            )

        if min(values) < 1 or max(values) > N:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Broj izvan intervala 1-39."
            )

        rows.append(
            sorted(values)
        )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    if len(draws) < 150:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws


def encode_draws(draws):

    binary = np.zeros(
        (len(draws), N),
        dtype=np.float64,
    )

    binary[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1.0

    if not np.all(
        binary.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravno binarno kodiranje."
        )

    return binary


def encode_observed_edges(draws):

    values = draws - 1

    edges = PAIR_INDEX[
        values[:, :-1],
        values[:, 1:],
    ]

    if edges.shape != (
        len(draws),
        K - 1,
    ):

        raise RuntimeError(
            "Neispravan broj veza sedmorke."
        )

    if np.any(edges < 0):

        raise RuntimeError(
            "Neispravno kodiranje odredista."
        )

    return edges


# ================================================================
# BASIC UTILITIES
# ================================================================

def format_combination(values):

    return " ".join(
        f"{int(value):02d}"
        for value in values
    )


def maximum_run(values):

    values = tuple(
        sorted(values)
    )

    if not values:
        return 0

    current = 1
    longest = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1

        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def check_combination(
    values,
    enforce_run=True,
):

    if len(values) != K:

        raise RuntimeError(
            "NEXT nema sedam brojeva."
        )

    if len(set(values)) != K:

        raise RuntimeError(
            "NEXT sadrzi duplikate."
        )

    if min(values) < 1 or max(values) > N:

        raise RuntimeError(
            "NEXT je izvan intervala 1-39."
        )

    if tuple(sorted(values)) != tuple(values):

        raise RuntimeError(
            "NEXT nije sortiran."
        )

    if enforce_run:

        if maximum_run(values) > MAX_RUN:

            raise RuntimeError(
                "Prekoracen maksimalni uzastopni niz."
            )


def reflect_coordinates(values):

    # Reflektujuca granica intervala [0,38].
    #
    # Koristi se samo za kontinuirano dinamicko
    # stanje cestice.

    width = float(
        N - 1
    )

    period = 2.0 * width

    reduced = np.mod(
        values,
        period,
    )

    return (
        width
        - np.abs(
            reduced - width
        )
    )


def safe_slope(
    cross,
    energy,
    stabilizer=1.0,
):

    return float(
        cross
        / (
            energy
            + stabilizer
        )
    )


# ================================================================
# HISTORICAL TRANSPORT RELATIONS
# ================================================================
#
# Za svaku vezu i -> j u poznatim kolima
# procenjuje se odstupanje od nezavisnosti.
#
# Informacija se koristi u funkciji troska
# optimalne dodele i u kvantnom propagatoru.
#
# ================================================================

class HistoricalTransportRelations:

    def __init__(self):

        self.transitions = 0

        self.source_count = np.zeros(
            N,
            dtype=np.float64,
        )

        self.target_count = np.zeros(
            N,
            dtype=np.float64,
        )

        self.joint = np.zeros(
            (N, N),
            dtype=np.float64,
        )

        self.distance_energy = 0.0
        self.distance_count = 0

    def matrix(self):

        if self.transitions == 0:

            return np.zeros(
                (N, N),
                dtype=np.float64,
            )

        count = float(
            self.transitions
        )

        source_probability = (
            self.source_count
            / count
        )

        target_probability = (
            self.target_count
            / count
        )

        expected = (
            count
            * source_probability[:, None]
            * target_probability[None, :]
        )

        variance = (
            expected
            * (
                1.0
                - source_probability[:, None]
            )
            * (
                1.0
                - target_probability[None, :]
            )
        )

        residual = (
            self.joint
            - expected
        ) / np.sqrt(
            variance
            + TRANSPORT_STABILIZER
        )

        relation = np.tanh(
            residual / 2.0
        )

        if not np.all(
            np.isfinite(relation)
        ):

            raise RuntimeError(
                "Neispravne transportne relacije."
            )

        return relation

    def spatial_scale(self):

        if self.distance_count == 0:

            return math.sqrt(
                (N * N - 1.0)
                / 24.0
            )

        mean_square = (
            self.distance_energy
            / self.distance_count
        )

        return max(
            1.0,
            0.50
            * math.sqrt(
                mean_square
            ),
        )

    def observe(
        self,
        source,
        target,
    ):

        source = np.asarray(
            source,
            dtype=np.int64,
        )

        target = np.asarray(
            target,
            dtype=np.int64,
        )

        self.source_count[
            source
        ] += 1.0

        self.target_count[
            target
        ] += 1.0

        self.joint[
            np.ix_(
                source,
                target,
            )
        ] += 1.0

        distance = (
            target[None, :]
            - source[:, None]
        ).astype(
            np.float64
        )

        self.distance_energy += float(
            np.sum(
                distance ** 2
            )
        )

        self.distance_count += (
            distance.size
        )

        self.transitions += 1


# ================================================================
# LAGRANGIAN PARTICLE TRACKING
# ================================================================
#
# Identitet cestica nije zapisan u CSV-u.
#
# Izmedju dva uzastopna kola rekonstruise se
# bijektivna dodela sedam cestica.
#
# Trosak ukljucuje:
#
# - rastojanje
# - prethodnu inerciju
# - naucenu istorijsku vezu
#
# ================================================================

class LagrangianTracker:

    def __init__(self):

        self.relations = (
            HistoricalTransportRelations()
        )

        self.position = None

        self.velocity = np.zeros(
            K,
            dtype=np.float64,
        )

        self.acceleration = np.zeros(
            K,
            dtype=np.float64,
        )

        self.reversal = np.zeros(
            K,
            dtype=np.float64,
        )

        self.velocity_cross = 0.0
        self.velocity_energy = 0.0

        self.acceleration_cross = 0.0
        self.acceleration_energy = 0.0

        self.reversal_cross = 0.0
        self.reversal_energy = 0.0

        self.transitions = 0

    def initialize(self, draw):

        self.position = np.asarray(
            draw,
            dtype=np.int64,
        ).copy()

        if len(
            np.unique(self.position)
        ) != K:

            raise ValueError(
                "Pocetne cestice nisu razlicite."
            )

    def motion_coefficients(self):

        velocity_gain = safe_slope(
            self.velocity_cross,
            self.velocity_energy,
            stabilizer=25.0,
        )

        acceleration_gain = safe_slope(
            self.acceleration_cross,
            self.acceleration_energy,
            stabilizer=25.0,
        )

        reversal_gain = safe_slope(
            self.reversal_cross,
            self.reversal_energy,
            stabilizer=25.0,
        )

        velocity_gain = float(
            np.tanh(
                velocity_gain
            )
        )

        acceleration_gain = float(
            np.tanh(
                acceleration_gain
            )
        )

        reversal_gain = float(
            np.tanh(
                reversal_gain
            )
        )

        return (
            velocity_gain,
            acceleration_gain,
            reversal_gain,
        )

    def transport_cost(
        self,
        destination,
        relation,
        scale,
    ):

        position = self.position.astype(
            np.float64
        )

        destination = np.asarray(
            destination,
            dtype=np.float64,
        )

        (
            velocity_gain,
            acceleration_gain,
            reversal_gain,
        ) = self.motion_coefficients()

        inertial_prediction = (
            position
            + velocity_gain
            * self.velocity
            + 0.5
            * acceleration_gain
            * self.acceleration
            + 0.25
            * reversal_gain
            * self.reversal
        )

        inertial_prediction = (
            reflect_coordinates(
                inertial_prediction
            )
        )

        distance = (
            destination[None, :]
            - position[:, None]
        ) / scale

        inertia_error = (
            destination[None, :]
            - inertial_prediction[:, None]
        ) / scale

        historical = relation[
            np.ix_(
                self.position,
                destination.astype(
                    np.int64
                ),
            )
        ]

        cost = (
            np.log1p(
                distance ** 2
            )
            + TRANSPORT_INERTIA_WEIGHT
            * np.log1p(
                inertia_error ** 2
            )
            - TRANSPORT_HISTORY_WEIGHT
            * historical
        )

        if not np.all(
            np.isfinite(cost)
        ):

            raise RuntimeError(
                "Neispravna transportna matrica."
            )

        return cost

    def snapshot(self):

        if self.position is None:

            raise RuntimeError(
                "Cestice nisu inicijalizovane."
            )

        (
            velocity_gain,
            acceleration_gain,
            reversal_gain,
        ) = self.motion_coefficients()

        return ParticleState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            acceleration=self.acceleration.copy(),
            reversal=self.reversal.copy(),
            relation=self.relations.matrix(),
            spatial_scale=(
                self.relations.spatial_scale()
            ),
            velocity_gain=velocity_gain,
            acceleration_gain=acceleration_gain,
            reversal_gain=reversal_gain,
        )

    def observe(self, draw):

        destination = np.asarray(
            draw,
            dtype=np.int64,
        )

        relation = self.relations.matrix()

        scale = self.relations.spatial_scale()

        cost = self.transport_cost(
            destination,
            relation,
            scale,
        )

        rows, columns = (
            linear_sum_assignment(
                cost
            )
        )

        if (
            len(rows) != K
            or len(np.unique(columns)) != K
        ):

            raise RuntimeError(
                "Optimalni transport nije bijektivan."
            )

        new_position = np.empty(
            K,
            dtype=np.int64,
        )

        new_position[
            rows
        ] = destination[
            columns
        ]

        if not np.array_equal(
            np.sort(new_position),
            np.sort(destination),
        ):

            raise RuntimeError(
                "Transport je promenio stvarno kolo."
            )

        new_velocity = (
            new_position
            - self.position
        ).astype(
            np.float64
        )

        new_acceleration = (
            new_velocity
            - self.velocity
        )

        changed_direction = (
            new_velocity
            * self.velocity
            < 0.0
        )

        new_reversal = np.where(
            changed_direction,
            new_velocity,
            0.0,
        )

        # Ucenje iz stvarnog sledeceg pomeraja
        # obavlja se tek nakon predikcije.

        if self.transitions >= 1:

            self.velocity_cross += float(
                np.dot(
                    self.velocity,
                    new_velocity,
                )
            )

            self.velocity_energy += float(
                np.dot(
                    self.velocity,
                    self.velocity,
                )
            )

        if self.transitions >= 2:

            self.acceleration_cross += float(
                np.dot(
                    self.acceleration,
                    new_velocity,
                )
            )

            self.acceleration_energy += float(
                np.dot(
                    self.acceleration,
                    self.acceleration,
                )
            )

            self.reversal_cross += float(
                np.dot(
                    self.reversal,
                    new_velocity,
                )
            )

            self.reversal_energy += float(
                np.dot(
                    self.reversal,
                    self.reversal,
                )
            )

        self.relations.observe(
            self.position,
            destination,
        )

        self.position = new_position

        self.velocity = new_velocity
        self.acceleration = new_acceleration
        self.reversal = new_reversal

        self.transitions += 1


# ================================================================
# COHERENT PARTICLE PROPAGATION
# ================================================================
#
# Tri prediktivne putanje:
#
# 1. Inercijalna putanja.
# 2. Putanja sa ubrzanjem.
# 3. Putanja sa promenom pravca.
#
# Cetvrta putanja je koherentna referenca.
#
# Za kontrolni model sva pomeranja su iskljucena.
#
# ================================================================

def particle_destinations(
    state,
    tracked,
):

    position = state.position.astype(
        np.float64
    )

    if not tracked:

        return np.stack(
            (
                position,
                position,
                position,
            ),
            axis=0,
        )

    inertial = (
        position
        + state.velocity_gain
        * state.velocity
    )

    accelerated = (
        position
        + state.velocity_gain
        * state.velocity
        + 0.5
        * state.acceleration_gain
        * state.acceleration
    )

    reversed_path = (
        position
        + state.velocity_gain
        * state.velocity
        + state.reversal_gain
        * state.reversal
    )

    destinations = np.stack(
        (
            inertial,
            accelerated,
            reversed_path,
        ),
        axis=0,
    )

    return reflect_coordinates(
        destinations
    )


def particle_wave(
    positions,
    destinations,
    relation,
    scale,
    path_index,
):

    distance = (
        POSITIONS[None, :]
        - destinations[:, None]
    ) / scale

    historical = relation[
        positions,
        :,
    ]

    # Ogranicena kompleksna amplituda.
    #
    # Prostorna amplituda koristi racionalno
    # opadanje sa udaljenoscu.

    magnitude = (
        1.0
        / np.sqrt(
            1.0
            + distance ** 2
        )
    )

    magnitude *= (
        0.80
        + 0.20
        * historical
    )

    phase_scale = (
        0.85,
        1.15,
        1.45,
    )[path_index]

    phase = (
        phase_scale
        * np.arctan(
            distance
        )
        + 0.75
        * historical
    )

    wave = (
        magnitude
        * np.exp(
            1j * phase
        )
    )

    return wave


# ================================================================
# COHERENT TWO-PARTICLE AMPLITUDE
# ================================================================
#
# Za odredista i,j:
#
# A(i,j) =
#
# sum_(a != b) psi_a(i) psi_b(j) / (7*6)
#
# Jedna rekonstruisana cestica ne moze
# istovremeno predstavljati oba izvora.
#
# Identitet:
#
# sum_(a != b) =
#
# (sum_a psi_a(i))(sum_b psi_b(j))
# - sum_a psi_a(i) psi_a(j)
#
# ================================================================

def two_particle_amplitude(wave):

    if wave.shape != (K, N):

        raise ValueError(
            "Neispravna dimenzija talasa cestica."
        )

    total = wave.sum(
        axis=0
    )

    direct = np.outer(
        total,
        total,
    )

    same_particle = (
        wave.T @ wave
    )

    coherent = (
        direct
        - same_particle
    ) / (
        K * (K - 1)
    )

    pair_amplitude = coherent[
        PAIR_LEFT,
        PAIR_RIGHT,
    ]

    if np.any(
        np.abs(pair_amplitude)
        > 1.0 + 1.0e-10
    ):

        raise RuntimeError(
            "Prekoracena granica amplitude para."
        )

    return pair_amplitude


# ================================================================
# QISKIT FOUR-PATH INTERFERENCE
# ================================================================
#
# q0-q9    adresni registar 741 para
# q10-q11  cetiri koherentne putanje
#
# |00> referentna amplituda
# |01> inercijalna putanja
# |10> putanja ubrzanja
# |11> promena pravca
#
# Kontrolisana faza povezuje putanje.
# Hadamard transformacije ih kombiniju.
#
# ================================================================

class QuantumLagrangianCircuit:

    def __init__(self):

        circuit = QuantumCircuit(
            TOTAL_QUBITS
        )

        circuit.p(
            math.pi / 7.0,
            10,
        )

        circuit.p(
            -math.pi / 9.0,
            11,
        )

        circuit.cp(
            math.pi / 3.0,
            10,
            11,
        )

        circuit.h(10)
        circuit.h(11)

        self.circuit = circuit

    def prepare_amplitudes(
        self,
        state,
        tracked,
    ):

        destinations = particle_destinations(
            state,
            tracked,
        )

        amplitudes = np.zeros(
            (
                4,
                ADDRESS_DIMENSION,
            ),
            dtype=np.complex128,
        )

        # Referentna amplituda garantuje
        # pozitivnu donju granicu izlaznog sektora.

        amplitudes[
            0,
            :PAIR_COUNT,
        ] = 1.0

        for path in range(3):

            wave = particle_wave(
                state.position,
                destinations[path],
                state.relation,
                state.spatial_scale,
                path,
            )

            coherent = (
                two_particle_amplitude(
                    wave
                )
            )

            amplitudes[
                path + 1,
                :PAIR_COUNT,
            ] = (
                WAVE_STRENGTH
                * coherent
            )

        flat = np.ascontiguousarray(
            amplitudes.reshape(-1),
            dtype=np.complex128,
        )

        norm = float(
            np.linalg.norm(
                flat
            )
        )

        if norm <= EPS:

            raise RuntimeError(
                "Nulta norma kvantnih putanja."
            )

        flat /= norm

        return flat

    def predict(
        self,
        state,
        tracked=True,
        verify=False,
    ):

        prepared = self.prepare_amplitudes(
            state,
            tracked,
        )

        initial = Statevector(
            prepared
        )

        # Prediktivna Qiskit evolucija.
        #
        # Izlazne amplitude direktno odredjuju
        # faktore zajednicke raspodele sedmorki.

        evolved = initial.evolve(
            self.circuit
        )

        output = evolved.data.reshape(
            4,
            ADDRESS_DIMENSION,
        )

        selected = output[
            0,
            :PAIR_COUNT,
        ].copy()

        born = (
            np.abs(selected) ** 2
        )

        if np.any(born <= 0.0):

            raise RuntimeError(
                "Nulta Born verovatnoca para."
            )

        if not np.all(
            np.isfinite(born)
        ):

            raise RuntimeError(
                "Neispravna kvantna raspodela."
            )

        if verify:

            norm = float(
                np.vdot(
                    evolved.data,
                    evolved.data,
                ).real
            )

            if abs(norm - 1.0) > 1.0e-10:

                raise RuntimeError(
                    "Qiskit evolucija nije normalizovana."
                )

            leakage = float(
                np.sum(
                    np.abs(
                        output[
                            :,
                            PAIR_COUNT:,
                        ]
                    ) ** 2
                )
            )

            if leakage > 1.0e-12:

                raise RuntimeError(
                    "Curenje izvan registra 741 para."
                )

            incoming = prepared.reshape(
                4,
                ADDRESS_DIMENSION,
            )

            expected = (
                incoming[0, :PAIR_COUNT]
                + np.exp(
                    1j * math.pi / 7.0
                )
                * incoming[1, :PAIR_COUNT]
                + np.exp(
                    -1j * math.pi / 9.0
                )
                * incoming[2, :PAIR_COUNT]
                + np.exp(
                    1j
                    * (
                        math.pi / 7.0
                        - math.pi / 9.0
                        + math.pi / 3.0
                    )
                )
                * incoming[3, :PAIR_COUNT]
            ) / 2.0

            if not np.allclose(
                selected,
                expected,
                atol=1.0e-11,
                rtol=1.0e-11,
            ):

                raise RuntimeError(
                    "Neispravna cetvorostruka interferencija."
                )

        # Zajednicki faktor skaliranja ne menja
        # raspodelu jer svaka sedmorka ima sest veza.

        log_scores = np.log(
            born
        )

        log_scores -= log_scores.mean()

        return log_scores


# ================================================================
# PREQUENTIAL QUANTUM HISTORY
# ================================================================
#
# Za predikciju kola t dostupni su samo podaci
# zakljucno sa kolom t-1.
#
# Optimalna dodela za kolo t izvodi se tek
# nakon formiranja njegove predikcije.
#
# ================================================================

def build_quantum_history(draws):

    zero_based = draws - 1

    count = len(draws)

    transitions = count - 1

    tracked = np.empty(
        (
            transitions,
            PAIR_COUNT,
        ),
        dtype=np.float64,
    )

    control = np.empty_like(
        tracked
    )

    observed_edges = encode_observed_edges(
        draws[1:]
    )

    tracker = LagrangianTracker()

    quantum = QuantumLagrangianCircuit()

    tracker.initialize(
        zero_based[0]
    )

    for t in range(
        1,
        count,
    ):

        state = tracker.snapshot()

        tracked[t - 1] = quantum.predict(
            state,
            tracked=True,
            verify=(
                t == 1
                or t == count // 2
            ),
        )

        # Kontrolni model nema pristup kretanju
        # rekonstruisanih cestica.

        control[t - 1] = quantum.predict(
            state,
            tracked=False,
            verify=False,
        )

        # Novi istorijski rezultat se tek sada
        # koristi za rekonstrukciju putanja.

        tracker.observe(
            zero_based[t]
        )

    if tracker.transitions != transitions:

        raise RuntimeError(
            "Nisu obradjeni svi istorijski prelazi."
        )

    if (
        tracker.relations.transitions
        != transitions
    ):

        raise RuntimeError(
            "Nepotpuna istorija transportnih relacija."
        )

    final_particles = tracker.snapshot()

    next_tracked = quantum.predict(
        final_particles,
        tracked=True,
        verify=True,
    )

    next_control = quantum.predict(
        final_particles,
        tracked=False,
        verify=True,
    )

    return QuantumHistory(
        tracked=tracked,
        control=control,
        observed_edges=observed_edges,
        next_tracked=next_tracked,
        next_control=next_control,
        final_particles=final_particles,
        transitions=transitions,
    )


# ================================================================
# EXACT ORDERED JOINT DISTRIBUTION
# ================================================================
#
# Za sortiranu sedmorku:
#
# s1 < s2 < ... < s7
#
# P(S) =
#
# product_(j=1..6) exp(beta * Q(s_j,s_(j+1)))
# ------------------------------------------------
# Z_7
#
# Q(i,j) je logaritamski faktor para dobijen
# iz koherentne Qiskit interferencije.
#
# Svaka sedmorka ima tacno jednu sortiranu putanju.
#
# ================================================================

def edge_matrix(
    edge_scores,
):

    matrix = np.full(
        (
            N,
            N,
        ),
        -np.inf,
        dtype=np.float64,
    )

    matrix[
        PAIR_LEFT,
        PAIR_RIGHT,
    ] = edge_scores

    return matrix


def exact_log_partition_batch(
    edge_scores,
    power,
    cardinality=K,
):

    edge_scores = np.asarray(
        edge_scores,
        dtype=np.float64,
    )

    if edge_scores.ndim == 1:

        edge_scores = edge_scores[
            None,
            :,
        ]

    batch = len(edge_scores)

    if edge_scores.shape[1] != PAIR_COUNT:

        raise ValueError(
            "Neispravan broj kvantnih faktora parova."
        )

    scaled = (
        power * edge_scores
    )

    shift = np.max(
        scaled,
        axis=1,
    )

    weights = np.exp(
        scaled
        - shift[:, None]
    )

    transitions = np.zeros(
        (
            batch,
            N,
            N,
        ),
        dtype=np.float64,
    )

    transitions[
        :,
        PAIR_LEFT,
        PAIR_RIGHT,
    ] = weights

    # Putanja sa jednim pocetnim elementom
    # nema jos nijednu ivicu.

    previous = np.ones(
        (
            batch,
            N,
        ),
        dtype=np.float64,
    )

    accumulated = np.zeros(
        batch,
        dtype=np.float64,
    )

    for length in range(
        2,
        cardinality + 1,
    ):

        current = np.einsum(
            "bi,bij->bj",
            previous,
            transitions,
            optimize=False,
        )

        scale = current.max(
            axis=1
        )

        if np.any(
            scale <= 0.0
        ):

            raise RuntimeError(
                "Nulta dinamicka particiona masa."
            )

        current /= scale[
            :,
            None,
        ]

        accumulated += np.log(
            scale
        )

        previous = current

    mass = previous.sum(
        axis=1
    )

    if np.any(mass <= 0.0):

        raise RuntimeError(
            "Nulta zavrsna particiona funkcija."
        )

    result = (
        np.log(mass)
        + accumulated
        + (cardinality - 1)
        * shift
    )

    if not np.all(
        np.isfinite(result)
    ):

        raise RuntimeError(
            "Neispravan log Z."
        )

    return result


def observed_log_score(
    edge_scores,
    observed_edges,
    power,
):

    selected = np.take_along_axis(
        edge_scores,
        observed_edges,
        axis=1,
    )

    return (
        power
        * selected.sum(axis=1)
    )


def period_nll(
    edge_history,
    observed_edges,
    start,
    stop,
    power,
):

    if stop <= start:

        raise ValueError(
            "Prazan evaluacioni period."
        )

    loss_sum = 0.0
    count = 0

    for left in range(
        start,
        stop,
        BATCH_SIZE,
    ):

        right = min(
            left + BATCH_SIZE,
            stop,
        )

        scores = edge_history[
            left:right
        ]

        outcome = observed_edges[
            left:right
        ]

        log_z = exact_log_partition_batch(
            scores,
            power,
        )

        direct = observed_log_score(
            scores,
            outcome,
            power,
        )

        losses = (
            log_z - direct
        )

        if not np.all(
            np.isfinite(losses)
        ):

            raise RuntimeError(
                "Neispravna NLL vrednost."
            )

        if np.any(
            losses < -1.0e-9
        ):

            raise RuntimeError(
                "Verovatnoca kombinacije prelazi jedan."
            )

        loss_sum += float(
            losses.sum()
        )

        count += len(losses)

    if count != stop - start:

        raise RuntimeError(
            "Nepotpuna evaluacija perioda."
        )

    return (
        loss_sum / count
    )


# ================================================================
# CHRONOLOGICAL CALIBRATION
# ================================================================
#
# Predznak i jacina kvantnog faktora
# biraju se na hronoloskoj validaciji.
#
# Kontrolni model prolazi isti postupak.
#
# ================================================================

def select_calibration(
    edge_history,
    observed_edges,
    train_end,
    validation_end,
):

    best_power = None
    best_loss = math.inf

    for power in POWER_GRID:

        loss = period_nll(
            edge_history,
            observed_edges,
            train_end,
            validation_end,
            power,
        )

        if DETAILS:

            print(
                f"POWER {power:+.5f} | "
                f"NLL {loss:.10f}"
            )

        if loss < best_loss:

            best_loss = loss
            best_power = float(
                power
            )

    if best_power is None:

        raise RuntimeError(
            "Nije izabrana skala kvantnog propagatora."
        )

    return Calibration(
        power=best_power,
        validation_nll=best_loss,
    )


# ================================================================
# EXACT GLOBAL MAP
# ================================================================
#
# Stanje optimizacije:
#
# - broj izabranih elemenata
# - poslednji izabrani broj
# - duzina zavrsnog uzastopnog niza
#
# Prelaz je dozvoljen samo prema vecem broju.
#
# Time je svaka sedmorka predstavljena
# jedinstvenom rastucom putanjom.
#
# ================================================================

def exact_ordered_map(
    matrix,
    cardinality=K,
    max_run=MAX_RUN,
):

    size = len(matrix)

    if cardinality > size:

        raise ValueError(
            "Kardinalnost prelazi broj odredista."
        )

    states = {}

    # Sve dozvoljene pocetne pozicije.

    for start in range(
        size - cardinality + 1
    ):

        states[
            (start, 1)
        ] = (
            0.0,
            (start,),
        )

    for length in range(
        2,
        cardinality + 1,
    ):

        updated = {}

        remaining = (
            cardinality
            - length
        )

        maximum_position = (
            size - remaining
        )

        for (
            previous,
            run,
        ), (
            score,
            values,
        ) in states.items():

            for current in range(
                previous + 1,
                maximum_position,
            ):

                if current == previous + 1:

                    next_run = run + 1

                else:

                    next_run = 1

                if next_run > max_run:
                    continue

                edge = float(
                    matrix[
                        previous,
                        current,
                    ]
                )

                if not math.isfinite(edge):
                    continue

                next_score = (
                    score + edge
                )

                next_values = (
                    values
                    + (current,)
                )

                key = (
                    current,
                    next_run,
                )

                old = updated.get(
                    key
                )

                if (
                    old is None
                    or next_score > old[0]
                    or (
                        next_score == old[0]
                        and next_values < old[1]
                    )
                ):

                    updated[key] = (
                        next_score,
                        next_values,
                    )

        if not updated:

            raise RuntimeError(
                "Nema legalnih nastavaka putanje."
            )

        states = updated

    best_score, best_values = min(
        states.values(),
        key=lambda item: (
            -item[0],
            item[1],
        ),
    )

    return (
        tuple(
            value + 1
            for value in best_values
        ),
        float(best_score),
    )


def direct_combination_score(
    values,
    matrix,
):

    indices = (
        np.asarray(
            values,
            dtype=np.int64,
        )
        - 1
    )

    return float(
        np.sum(
            matrix[
                indices[:-1],
                indices[1:],
            ]
        )
    )


# ================================================================
# INDEPENDENT PARTITION
# ================================================================
#
# Nezavisna rekurzija pocinje od poslednjeg
# elementa i sabira putanje unazad.
#
# ================================================================

def independent_log_partition(
    matrix,
    cardinality=K,
):

    size = len(matrix)

    finite = matrix[
        np.isfinite(matrix)
    ]

    if len(finite) == 0:

        raise RuntimeError(
            "Prazna matrica faktora."
        )

    shift = float(
        finite.max()
    )

    weights = np.exp(
        matrix - shift
    )

    previous = np.ones(
        size,
        dtype=np.float64,
    )

    for length in range(
        2,
        cardinality + 1,
    ):

        current = np.zeros(
            size,
            dtype=np.float64,
        )

        for first in range(size):

            current[first] = float(
                np.dot(
                    weights[
                        first,
                        first + 1:,
                    ],
                    previous[
                        first + 1:
                    ],
                )
            )

        previous = current

    total = float(
        previous.sum()
    )

    if total <= 0.0:

        raise RuntimeError(
            "Nulta nezavisna particiona funkcija."
        )

    return (
        math.log(total)
        + (cardinality - 1)
        * shift
    )


# ================================================================
# FINAL PREDICTION
# ================================================================

def final_prediction(
    next_edges,
    power,
):

    scaled = (
        power
        * next_edges
    )

    matrix = edge_matrix(
        scaled
    )

    log_z = float(
        exact_log_partition_batch(
            next_edges,
            power,
        )[0]
    )

    independent = independent_log_partition(
        matrix
    )

    if not math.isclose(
        log_z,
        independent,
        rel_tol=1.0e-10,
        abs_tol=1.0e-10,
    ):

        raise RuntimeError(
            "Neusaglasene particione funkcije."
        )

    unrestricted, free_score = (
        exact_ordered_map(
            matrix,
            cardinality=K,
            max_run=K,
        )
    )

    combination, score = (
        exact_ordered_map(
            matrix,
            cardinality=K,
            max_run=MAX_RUN,
        )
    )

    check_combination(
        unrestricted,
        enforce_run=False,
    )

    check_combination(
        combination,
        enforce_run=True,
    )

    direct = direct_combination_score(
        combination,
        matrix,
    )

    if not math.isclose(
        direct,
        score,
        rel_tol=1.0e-11,
        abs_tol=1.0e-11,
    ):

        raise RuntimeError(
            "Direktni skor nije saglasan sa MAP."
        )

    direct_free = direct_combination_score(
        unrestricted,
        matrix,
    )

    if not math.isclose(
        direct_free,
        free_score,
        rel_tol=1.0e-11,
        abs_tol=1.0e-11,
    ):

        raise RuntimeError(
            "Neispravan slobodni maksimum."
        )

    if score > free_score + 1.0e-10:

        raise RuntimeError(
            "Ograniceni maksimum prelazi slobodni."
        )

    if maximum_run(
        unrestricted
    ) <= MAX_RUN:

        if not math.isclose(
            score,
            free_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Promenjen dozvoljeni slobodni maksimum."
            )

    log_probability = (
        score - log_z
    )

    if log_probability > 1.0e-10:

        raise RuntimeError(
            "NEXT verovatnoca prelazi jedan."
        )

    free_log_probability = (
        free_score - log_z
    )

    neutral = (
        -math.log(
            TOTAL_COMBINATIONS
        )
    )

    if free_log_probability < neutral - 1.0e-9:

        raise RuntimeError(
            "Maksimum je manji od proseka raspodele."
        )

    if abs(
        free_log_probability - neutral
    ) <= 1.0e-12:

        raise RuntimeError(
            "Degenerisana zavrsna kvantna raspodela."
        )

    return MapResult(
        combination=combination,
        score=score,
        unrestricted=unrestricted,
        unrestricted_score=free_score,
        log_partition=log_z,
        log_probability=log_probability,
    )


# ================================================================
# INTERNAL MATHEMATICAL CHECKS
# ================================================================

def check_reflection():

    values = np.array(
        [
            -77.0,
            -40.0,
            -1.0,
            0.0,
            19.0,
            38.0,
            39.0,
            76.0,
            77.0,
        ],
        dtype=np.float64,
    )

    reflected = reflect_coordinates(
        values
    )

    expected = np.array(
        [
            1.0,
            36.0,
            1.0,
            0.0,
            19.0,
            38.0,
            37.0,
            0.0,
            1.0,
        ],
        dtype=np.float64,
    )

    if not np.allclose(
        reflected,
        expected,
        atol=1.0e-12,
    ):

        raise RuntimeError(
            "Neispravna refleksija granica."
        )


def check_transport_assignment():

    tracker = LagrangianTracker()

    first = np.asarray(
        [0, 4, 9, 14, 21, 28, 35],
        dtype=np.int64,
    )

    second = np.asarray(
        [1, 5, 10, 15, 22, 29, 36],
        dtype=np.int64,
    )

    tracker.initialize(
        first
    )

    relation = tracker.relations.matrix()

    scale = tracker.relations.spatial_scale()

    cost = tracker.transport_cost(
        second,
        relation,
        scale,
    )

    rows, columns = (
        linear_sum_assignment(
            cost
        )
    )

    selected_cost = float(
        cost[
            rows,
            columns,
        ].sum()
    )

    from itertools import permutations

    brute_cost = min(
        sum(
            float(
                cost[
                    index,
                    permutation[index],
                ]
            )
            for index in range(K)
        )
        for permutation in permutations(
            range(K)
        )
    )

    if not math.isclose(
        selected_cost,
        brute_cost,
        rel_tol=1.0e-11,
        abs_tol=1.0e-11,
    ):

        raise RuntimeError(
            "Transport nije globalno optimalan."
        )

    tracker.observe(
        second
    )

    if not np.array_equal(
        np.sort(
            tracker.position
        ),
        second,
    ):

        raise RuntimeError(
            "Pogresna rekonstrukcija cestica."
        )


def check_two_particle_amplitude():

    source = np.arange(
        K,
        dtype=np.float64,
    )[:, None]

    target = np.arange(
        N,
        dtype=np.float64,
    )[None, :]

    wave = (
        0.75
        * np.exp(
            1j
            * (
                0.13 * source
                + 0.07 * target
                + 0.03
                * source
                * target
            )
        )
    )

    calculated = (
        two_particle_amplitude(
            wave
        )
    )

    for left, right in (
        (0, 1),
        (3, 17),
        (8, 29),
        (18, 38),
    ):

        direct = sum(
            wave[a, left]
            * wave[b, right]
            for a in range(K)
            for b in range(K)
            if a != b
        ) / (
            K * (K - 1)
        )

        index = PAIR_INDEX[
            left,
            right,
        ]

        if not np.allclose(
            direct,
            calculated[index],
            atol=1.0e-11,
            rtol=1.0e-11,
        ):

            raise RuntimeError(
                "Neispravna dvocesticna amplituda."
            )


def check_quantum_propagation():

    position = np.array(
        [0, 5, 9, 15, 22, 30, 37],
        dtype=np.int64,
    )

    velocity = np.array(
        [2, -3, 4, -2, 1, 3, -4],
        dtype=np.float64,
    )

    acceleration = np.array(
        [1, 2, -2, 3, -3, 1, 2],
        dtype=np.float64,
    )

    reversal = np.array(
        [0, -3, 0, -2, 0, 3, 0],
        dtype=np.float64,
    )

    state = ParticleState(
        position=position,
        velocity=velocity,
        acceleration=acceleration,
        reversal=reversal,
        relation=np.zeros(
            (N, N),
            dtype=np.float64,
        ),
        spatial_scale=7.0,
        velocity_gain=0.60,
        acceleration_gain=0.40,
        reversal_gain=-0.25,
    )

    quantum = QuantumLagrangianCircuit()

    tracked = quantum.predict(
        state,
        tracked=True,
        verify=True,
    )

    control = quantum.predict(
        state,
        tracked=False,
        verify=True,
    )

    if np.allclose(
        tracked,
        control,
        atol=1.0e-12,
    ):

        raise RuntimeError(
            "Kretanje cestica ne utice na kvantni izlaz."
        )

    # Permutacija identiteta cestica ne sme
    # promeniti zajednicku amplitudu.

    permutation = np.array(
        [3, 1, 5, 0, 6, 2, 4],
        dtype=np.int64,
    )

    permuted = ParticleState(
        position=position[
            permutation
        ],
        velocity=velocity[
            permutation
        ],
        acceleration=acceleration[
            permutation
        ],
        reversal=reversal[
            permutation
        ],
        relation=state.relation.copy(),
        spatial_scale=state.spatial_scale,
        velocity_gain=state.velocity_gain,
        acceleration_gain=state.acceleration_gain,
        reversal_gain=state.reversal_gain,
    )

    changed = quantum.predict(
        permuted,
        tracked=True,
        verify=True,
    )

    if not np.allclose(
        tracked,
        changed,
        atol=1.0e-10,
        rtol=1.0e-10,
    ):

        raise RuntimeError(
            "Rezultat zavisi od oznake identiteta cestica."
        )


def check_neutral_partition():

    scores = np.zeros(
        PAIR_COUNT,
        dtype=np.float64,
    )

    calculated = float(
        exact_log_partition_batch(
            scores,
            power=1.0,
        )[0]
    )

    expected = math.log(
        TOTAL_COMBINATIONS
    )

    if not math.isclose(
        calculated,
        expected,
        rel_tol=1.0e-11,
        abs_tol=1.0e-11,
    ):

        raise RuntimeError(
            "Neispravna neutralna normalizacija."
        )


def check_weighted_partition():

    index = np.arange(
        PAIR_COUNT,
        dtype=np.float64,
    )

    scores = (
        0.35
        * np.sin(
            index * 0.17
        )
        + 0.25
        * np.cos(
            index * 0.29
        )
    )

    for power in (
        -0.75,
        0.05,
        1.0,
    ):

        forward = float(
            exact_log_partition_batch(
                scores,
                power,
            )[0]
        )

        backward = independent_log_partition(
            edge_matrix(
                power * scores
            )
        )

        if not math.isclose(
            forward,
            backward,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Nesaglasne particione rekurzije."
            )


def check_small_map():

    size = 14
    cardinality = 7

    left, right = np.triu_indices(
        size,
        k=1,
    )

    index = np.arange(
        len(left),
        dtype=np.float64,
    )

    for variant in range(4):

        matrix = np.full(
            (size, size),
            -np.inf,
            dtype=np.float64,
        )

        scores = (
            0.60
            * np.sin(
                (
                    0.17
                    + 0.09 * variant
                )
                * index
            )
            + 0.20
            * np.cos(
                0.23 * index
            )
        )

        if variant == 2:

            scores += (
                (right == left + 1)
                & (right < 7)
            ).astype(
                np.float64
            ) * 4.0

        if variant == 3:

            scores[:] = 0.0

        matrix[
            left,
            right,
        ] = scores

        brute_partition = 0.0
        brute_free = -math.inf
        brute_valid = -math.inf

        for values in combinations(
            range(1, size + 1),
            cardinality,
        ):

            score = direct_combination_score(
                values,
                matrix,
            )

            brute_partition += math.exp(
                score
            )

            brute_free = max(
                brute_free,
                score,
            )

            if maximum_run(
                values
            ) <= MAX_RUN:

                brute_valid = max(
                    brute_valid,
                    score,
                )

        free_values, free_score = (
            exact_ordered_map(
                matrix,
                cardinality=cardinality,
                max_run=cardinality,
            )
        )

        valid_values, valid_score = (
            exact_ordered_map(
                matrix,
                cardinality=cardinality,
                max_run=MAX_RUN,
            )
        )

        if not math.isclose(
            free_score,
            brute_free,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Slobodni MAP nije saglasan "
                "sa potpunom enumeracijom."
            )

        if not math.isclose(
            valid_score,
            brute_valid,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Ograniceni MAP nije saglasan "
                "sa potpunom enumeracijom."
            )

        calculated_z = independent_log_partition(
            matrix,
            cardinality,
        )

        if not math.isclose(
            calculated_z,
            math.log(brute_partition),
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Mala particiona funkcija nije saglasna "
                "sa potpunom enumeracijom."
            )


def check_chronology():

    draws = []

    for row in range(12):

        values = (
            (
                row * 3
                + np.arange(K) * 5
            ) % N
        ) + 1

        draws.append(
            np.sort(values)
        )

    draws = np.asarray(
        draws,
        dtype=np.int64,
    )

    first = build_quantum_history(
        draws
    )

    changed = draws.copy()

    changed[-1] = np.asarray(
        [2, 7, 11, 16, 23, 31, 38],
        dtype=np.int64,
    )

    second = build_quantum_history(
        changed
    )

    if not np.allclose(
        first.tracked,
        second.tracked,
        atol=1.0e-11,
    ):

        raise RuntimeError(
            "Buduci ishod menja istorijsku predikciju."
        )

    if not np.allclose(
        first.control,
        second.control,
        atol=1.0e-11,
    ):

        raise RuntimeError(
            "Buduci ishod menja kontrolnu predikciju."
        )


def run_internal_checks():

    if TOTAL_COMBINATIONS != 15380937:

        raise RuntimeError(
            "Neispravan broj kombinacija 7/39."
        )

    if PAIR_COUNT != 741:

        raise RuntimeError(
            "Neispravan broj odredista parova."
        )

    if TOTAL_DIMENSION != 4096:

        raise RuntimeError(
            "Neispravna dimenzija kvantnog registra."
        )

    if 3.0 * WAVE_STRENGTH >= 1.0:

        raise RuntimeError(
            "Nije garantovana pozitivnost "
            "interferencionog sektora."
        )

    check_reflection()

    check_transport_assignment()

    check_two_particle_amplitude()

    check_quantum_propagation()

    check_neutral_partition()

    check_weighted_partition()

    check_small_map()

    check_chronology()


# ================================================================
# PROCESS ONE CSV
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    print()
    print(path.name)

    history = build_quantum_history(
        draws
    )

    transitions = (
        history.transitions
    )

    train_end = int(
        transitions
        * TRAIN_RATIO
    )

    validation_end = int(
        transitions
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        1 < train_end
        < validation_end
        < transitions
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # ------------------------------------------------------------
    # LAGRANGIAN MODEL
    # ------------------------------------------------------------

    calibration = select_calibration(
        history.tracked,
        history.observed_edges,
        train_end,
        validation_end,
    )

    test_nll = period_nll(
        history.tracked,
        history.observed_edges,
        validation_end,
        transitions,
        calibration.power,
    )

    # ------------------------------------------------------------
    # CONTROL MODEL
    # ------------------------------------------------------------

    control_calibration = select_calibration(
        history.control,
        history.observed_edges,
        train_end,
        validation_end,
    )

    control_nll = period_nll(
        history.control,
        history.observed_edges,
        validation_end,
        transitions,
        control_calibration.power,
    )

    # Kontrola sa potpuno istom skalom kao
    # kod modela sa pracenjem cestica.

    matched_control_nll = period_nll(
        history.control,
        history.observed_edges,
        validation_end,
        transitions,
        calibration.power,
    )

    print(
        f"VALIDACIJA | NLL "
        f"{calibration.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{test_nll:.8f}"
    )

    print(
        f"BEZ PUTANJA| NLL "
        f"{control_nll:.8f}"
    )

    print(
        f"DELTA NLL  | "
        f"{control_nll - test_nll:+.8f}"
    )

    # ------------------------------------------------------------
    # NEXT
    # ------------------------------------------------------------

    result = final_prediction(
        history.next_tracked,
        calibration.power,
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.combination)}"
    )

    if maximum_run(
        result.unrestricted
    ) > MAX_RUN:

        print(
            "PROVERA    | Slobodni maksimum "
            "ima vise od 4 uzastopna broja."
        )

        print(
            f"SLOBODNI   | "
            f"{format_combination(result.unrestricted)}"
        )

    if DETAILS:

        state = history.final_particles

        print(
            f"KOLA       | {len(draws)}"
        )

        print(
            f"PRELAZI    | {transitions}"
        )

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | "
            f"{validation_end - train_end}"
        )

        print(
            f"TEST       | "
            f"{transitions - validation_end}"
        )

        print(
            f"POWER      | "
            f"{calibration.power:+.8f}"
        )

        print(
            f"CONTROL P  | "
            f"{control_calibration.power:+.8f}"
        )

        print(
            f"MATCHED NLL| "
            f"{matched_control_nll:.8f}"
        )

        print(
            f"VELOCITY   | "
            f"{state.velocity_gain:+.10f}"
        )

        print(
            f"ACCEL      | "
            f"{state.acceleration_gain:+.10f}"
        )

        print(
            f"REVERSAL   | "
            f"{state.reversal_gain:+.10f}"
        )

        print(
            f"SCALE      | "
            f"{state.spatial_scale:.10f}"
        )

        print(
            f"LOG Z      | "
            f"{result.log_partition:.12f}"
        )

        print(
            f"LOG P      | "
            f"{result.log_probability:.12f}"
        )

        print(
            f"P NEXT     | "
            f"{math.exp(result.log_probability):.12e}"
        )

        motion_difference = float(
            np.max(
                np.abs(
                    history.next_tracked
                    - history.next_control
                )
            )
        )

        print(
            f"MOTION     | "
            f"{motion_difference:.12e}"
        )

        print("LAGRANGIAN PARTICLES")

        for particle in range(K):

            print(
                f"P{particle + 1} | "
                f"X {int(state.position[particle]) + 1:02d} | "
                f"V {state.velocity[particle]:+6.2f} | "
                f"A {state.acceleration[particle]:+6.2f} | "
                f"R {state.reversal[particle]:+6.2f}"
            )

    digest = hashlib.sha256(
        draws.tobytes()
    ).hexdigest()

    return FileResult(
        filename=path.name,
        digest=digest,
        combination=result.combination,
        edge_scores=(
            calibration.power
            * history.next_tracked.copy()
        ),
        log_probability=result.log_probability,
        power=calibration.power,
    )


# ================================================================
# DUPLICATE NEXT DIAGNOSTICS
# ================================================================

def inspect_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if (
            first.combination
            != second.combination
        ):

            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.filename)
        print(second.filename)

        if first.digest == second.digest:

            print(
                "Identicni ulazni podaci."
            )

            continue

        first_scores = (
            first.edge_scores
            - first.edge_scores.mean()
        )

        second_scores = (
            second.edge_scores
            - second.edge_scores.mean()
        )

        edge_difference = float(
            np.max(
                np.abs(
                    first_scores
                    - second_scores
                )
            )
        )

        probability_difference = abs(
            first.log_probability
            - second.log_probability
        )

        if edge_difference <= 1.0e-12:

            print(
                "Razlicite istorije daju prakticno "
                "iste kvantne faktore parova."
            )

            print(
                "Potrebna provera degeneracije modela."
            )

        else:

            print(
                "Razliciti Lagrangian propagatori "
                "imaju isti NEXT maksimum."
            )

        print(
            f"DELTA EDGE | "
            f"{edge_difference:.12e}"
        )

        print(
            f"DELTA LOG P| "
            f"{probability_difference:.12e}"
        )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 66)

    print(
        "Quantum Lagrangian Fluid Motion V1"
    )

    print(
        "Optimal Transport | Velocity | Acceleration"
    )

    print(
        "Qiskit 12 Qubits | Two-Particle Interference"
    )

    print(
        "741 Pair Destinations | Exact Global MAP"
    )

    print("=" * 66)

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

    inspect_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Lagrangian Fluid Motion V1
Optimal Transport | Velocity | Acceleration
Qiskit 12 Qubits | Two-Particle Interference
741 Pair Destinations | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54843677
TEST       | NLL 16.54861614
BEZ PUTANJA| NLL 16.54850990
DELTA NLL  | -0.00010624
NEXT       | 08 09 10 11 16 17 18
PROVERA    | Slobodni maksimum ima vise od 4 uzastopna broja.
SLOBODNI   | 08 09 10 11 12 16 17

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54720071
TEST       | NLL 16.55011403
BEZ PUTANJA| NLL 16.54876388
DELTA NLL  | -0.00135015
NEXT       | 08 11 12 13 14 16 18

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54837365
TEST       | NLL 16.54784300
BEZ PUTANJA| NLL 16.54866787
DELTA NLL  | +0.00082487
NEXT       | 24 28 29 31 35 36 38

==================================================================
"""



"""
Lagrangian Fluid Dynamics.

Praćenje individualnih putanja kroz vreme — MIT Fluid Mechanics.

Za NEXT:
- Sedam izvučenih brojeva predstavljam kao sedam čestica.
- Optimalnim transportom povezujem čestice uzastopnih kola, uz učenje troška povezivanja iz istorije.
- Pratim brzinu, ubrzanje i promenu pravca rekonstruisanih putanja.
- Qiskit simulira koherentnu evoluciju mogućih nastavaka.
- Interferencija amplituda određuje zajedničku raspodelu naredne sedmorke.
Posebno sam proverio da li rekonstruisane putanje daju bolje predikcije od modela bez njihovog praćenja.

Program hronološki povezuje sedmorke i meri doprinos rekonstruisanih putanja na testu.

Sedam brojeva predstavljam kao sedam čestica čije putanje rekonstruišemo između uzastopnih kola.

Optimalna dodela povezuje čestice prema naučenim istorijskim vezama, rastojanju i prethodnom kretanju.
- Qiskit 12 kubita — 741 moguće odredište para i četiri koherentne putanje.
- Lagrangian dinamika — položaj, brzina, ubrzanje i promena pravca.
- Kvantna interferencija — zajednički uticaj različitih čestica na buduća odredišta.
- Egzaktni MAP — optimizacija kompletne sedmorke preko povezanih odredišta.
- Kontrolni model — ista kvantna konstrukcija sa isključenim kretanjem čestica.



DELTA NLL pokazuje doprinos rekonstruisanih putanja. Pozitivna vrednost znači da je Lagrangian model ostvario niži NLL na testnom periodu.

Optimalni transport i učenje dinamike izvršavaju se klasično. Qiskit direktno proizvodi interferencione amplitude 741 para. Zajednička raspodela sedmorki koristi šest veza između susednih elemenata sortirane kombinacije.

Matematički sam pregledao konstrukciju i ugradio provere optimalne dodele, interferencije, hronologije, normalizacije i globalnog maksimuma. 
"""
