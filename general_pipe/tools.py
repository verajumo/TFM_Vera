
import qibo
from qibo import gates, Circuit
from qibo.noise import IBMQNoiseModel
import numpy as np
import random
from qibo import set_backend
from qibo.noise import NoiseModel, DepolarizingError, ThermalRelaxationError, ReadoutError
import networkx as nx
import copy
import matplotlib.pyplot as plt
import os
from datetime import datetime
from scipy.optimize import curve_fit, root
from pathlib import Path
from datetime import datetime
import json, gzip, collections
import glob
import re




qibo.set_backend("qibojit")






# CALIBRATION DATA PLOTS

def plot_calibration(qubit_params, cx_fidelities, chip_name, outdir):
    qubits = sorted(qubit_params.keys())
    T1 = [qubit_params[q]['t1'] for q in qubits]
    T2 = [qubit_params[q]['t2'] for q in qubits]
    gate1q = [qubit_params[q]['f1q'] for q in qubits]
    readout = [qubit_params[q]['f_ro'] for q in qubits]

    cx_labels = [f'{p[0]}-{p[1]}' for p in cx_fidelities]
    cx_values = list(cx_fidelities.values())

    x = np.arange(len(qubits))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))

    # T1 and T2
    w = 0.35
    ax[0].bar(x - w/2, T1, w, label='T1')
    ax[0].bar(x + w/2, T2, w, label='T2')
    ax[0].set(xlabel='Qubit', ylabel=r'$\mu s$', title='Coherence times')
    ax[0].set_xticks(x, qubits)
    ax[0].legend()

    # 1Q gate
    ax[1].bar(x, gate1q, color='goldenrod')
    ax[1].set(xlabel='Qubit', ylabel='Fidelity (%)', title='1Q gate',
              ylim=(min(gate1q) - 0.5, 100))
    ax[1].set_xticks(x, qubits)

    # Readout
    ax[2].bar(x, readout, color='teal')
    ax[2].set(xlabel='Qubit', ylabel='Fidelity (%)', title='Readout',
              ylim=(min(readout) - 2, 100))
    ax[2].set_xticks(x, qubits)

    # 2Q gate
    ax[3].bar(cx_labels, cx_values, color='indianred')
    ax[3].set(xlabel='Pair', ylabel='Fidelity (%)', title='2Q gates',
              ylim=(min(cx_values) - 5, 100))
    ax[3].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    outpath = f'{outdir}/calibracion_{chip_name}.png'
    plt.savefig(outpath, dpi=200)
    plt.show()

    return outpath






# NOISE MODEL construction

# cambio de unidades para usar los mismos parámetros que la funcion anterior

def to_noise_model_units(qubit_params_raw, cx_fidelities_raw):
    """Convierte de unidades 'legibles' (µs, %) a las que espera build_noise_model (s, fracción)."""
    qubit_params = {
        q: {"t1": p["t1"] * 1e-6, "t2": p["t2"] * 1e-6, "f1q": p["f1q"] / 100, "f_ro": p["f_ro"] / 100}
        for q, p in qubit_params_raw.items()
    }
    cx_fidelities = {pair: f / 100 for pair, f in cx_fidelities_raw.items()}
    return qubit_params, cx_fidelities


PHYS_TO_LOGICAL = {4: 1, 5: 2, 6: 0, 7: 3, 8: 4}

def to_noise_model_units_map(qubit_params_raw, cx_fidelities_raw, index_map=PHYS_TO_LOGICAL):
    """Convierte unidades (µs, %) → (s, fracción) y remapea índices físicos (4-8) a lógicos (0-4)."""
    qubit_params = {
        index_map[q]: {"t1": p["t1"] * 1e-6, "t2": p["t2"] * 1e-6, "f1q": p["f1q"] / 100, "f_ro": p["f_ro"] / 100}
        for q, p in qubit_params_raw.items()
    }
    cx_fidelities = {
        (index_map[a], index_map[b]): f / 100 for (a, b), f in cx_fidelities_raw.items()
    }
    return qubit_params, cx_fidelities

SINGLE_QUBIT_GATES = [gates.H, gates.X, gates.RX, gates.RY]


def make_noise_applier(qubit_params, two_qubit_fidelities, gate_time_1q=40e-9, gate_time_2q=100e-9):
    noise_model = NoiseModel()
    for q, p in qubit_params.items():
        for gate in SINGLE_QUBIT_GATES:
            noise_model.add(ThermalRelaxationError(t1=p["t1"], t2=p["t2"], time=gate_time_1q), gate, qubits=q)
            noise_model.add(DepolarizingError(lam=1 - p["f1q"]), gate, qubits=q)
        e = 1 - p["f_ro"]
        noise_model.add(ReadoutError(probabilities=[[1 - e, e], [e, 1 - e]]), gate=gates.M, qubits=q)

    def apply(circuit):
        noisy = noise_model.apply(circuit)
        final = noisy.__class__(noisy.nqubits, density_matrix=noisy.density_matrix)
        for gate in noisy.queue:
            final.add(gate)
            if isinstance(gate, gates.CNOT):
                control = gate.control_qubits[0]
                target = gate.target_qubits[0]
                if (control, target) in two_qubit_fidelities:
                    fid = two_qubit_fidelities[(control, target)]
                elif (target, control) in two_qubit_fidelities:
                    fid = two_qubit_fidelities[(target, control)]
                else:
                    raise KeyError(f"No fidelity for CNOT({control},{target})")
                final.add(gates.DepolarizingChannel((control, target), lam=1 - fid))
                for q in (control, target):
                    p = qubit_params[q]
                    final.add(gates.ThermalRelaxationChannel(q, [p["t1"], p["t2"], gate_time_2q]))
        return final

    return apply







# GHZ generation circuit

def GHZ_state_parallel(N,density_matrix=False):
    """
    Raíz: índice 12 (centro, qubit físico 22)
    """
    c = Circuit(N, density_matrix=density_matrix)
    
    root = N // 2  # qubit raíz = centro de la cadena = índice 12
    
    # Estado inicial de la "frontera" entrelazada
    c.add(gates.H(root))
    
    entrelazados = {root}
    izq = root - 1   # puntero izquierdo
    der = root + 1   # puntero derecho
    rondas = []
    
    while izq >= 0 or der < N:
        ronda = []
        
        # Cada qubit en el borde izquierdo propaga a su vecino libre
        if izq >= 0:
            # El qubit entrelazado más cercano por la izquierda
            ctrl_izq = izq + 1
            ronda.append(gates.CNOT(ctrl_izq, izq))
            entrelazados.add(izq)
            izq -= 1
        
        # Cada qubit en el borde derecho propaga a su vecino libre
        if der < N:
            ctrl_der = der - 1
            ronda.append(gates.CNOT(ctrl_der, der))
            entrelazados.add(der)
            der += 1
        
        rondas.append(ronda)
        c.add(ronda)
    
    return c, rondas



def GHZ_9q(N, density_matrix=False):
    LAYERS = {
        3: [[(1, 0)], [(1, 2)]],
        4: [[(1, 0)], [(1, 2)], [(2, 3)]],
        5: [[(1, 0)], [(1, 2)], [(2, 3)], [(0, 4)]],
    }
    root = 1
    c = Circuit(N, density_matrix=density_matrix)   # <-- N, no 9
    c.add(gates.H(root))
    rondas = 0
    for layer in LAYERS[N]:
        for ctrl, targ in layer:
            c.add(gates.CNOT(ctrl, targ))
        rondas += 1
    return c, rondas
    
        




   



###################### MQS #######################

# 1. Population measurement

# para noisy simulation

def measure_population(N, circuit, nshots):
    c= copy.deepcopy(circuit)
    c.add(gates.M(*range(N)))
    result = c(nshots=nshots)
    freq = result.frequencies() 
    # se utiliza para contar cuántas veces se obtuvo cada estado cuántico (resultado de medición) 
    # al final de la ejecución de un circuito. Devuelve un diccionario donde las claves son los 
    # estados medidos (en formato de cadena de bits) y los valores son las frecuencias (número de veces que se midió cada estado).
    
    state_000 = '0' * N
    state_111 = '1' * N

    p000 = freq.get(state_000, 0) / nshots
    p111 = freq.get(state_111, 0) / nshots
    # freq.get busca en el diccionario freq la clave state_000 o state_111, y devuelve cuantas veces aparec
    # ponemos ,0 para que si no aparece ese estado, devuelva 0 en vez de error
    # Divide el número de veces que apareció ese estado entre el número total de disparos (shots) o repeticiones que tuvo el experimento
    population = p000 + p111
    
    #print(f"P(|{'0'*N}⟩) = {p000:.4f}")
    #print(f"P(|{'1'*N}⟩) = {p111:.4f}")
    #print(f"Población GHZ   = {population:.4f}  (ideal=1.0)")
    return population, freq

# para resultados experimentaales

def population_from_counts(counts, nshots=None):
    """GHZ population P = P(00...0) + P(11...1) from a measurement counts dict."""
    N = len(next(iter(counts)))
    if nshots is None:
        nshots = sum(counts.values())
    p0 = counts.get('0' * N, 0) / nshots
    p1 = counts.get('1' * N, 0) / nshots
    return p0 + p1, p0, p1


def GHZ_inverse(N, rondas, LAYERS):
    root = 1  # misma raíz que GHZ_9q, NO N//2
    inv_c = Circuit(N, density_matrix=True)
    for layer in reversed(LAYERS[N]):
        for ctrl, targ in reversed(layer):
            inv_c.add(gates.CNOT(ctrl, targ))
    inv_c.add(gates.H(root))
    return inv_c





# 2. Coherence measurement

### MQC simulación general, sin tener en cuenta topología

def measure_coherence(N, circuit,rondas, nshots, refocused=True, LAYERS=None, noise_model=None):
    #npi es el numero de muestreos de φ que vamos a tomar, es decir, cuántos puntos de la curva I(φ) vamos a medir
    nphis = np.arange(0, int(2*N+2)) # array que empieza por 0, luego 1, luego 2, hasta 2N+1 (inclusive). Entonces tiene que medir 2N+2
    phi_values = np.pi*nphis/(N+1)  # no uniforme, segun paper 2021, array de tamaño 2N+2
    
    inv_c = GHZ_inverse(N, rondas, LAYERS=LAYERS)  # circuito inverso de GHZ, para desentrelazar el estado GHZ y poder medir la coherencia
    state_000 = '0' * N
    S_phi = np.zeros(len(phi_values))

    for k, phi in enumerate(phi_values):
        c = copy.deepcopy(circuit)
        
        if refocused:
            c.add([gates.X(i) for i in range(N)])  # refocusing global (pi-pulse)

        c.add([gates.RZ(i, theta=phi) for i in range(N)])  # rotación Z con ángulo φ

        # GHZ inverso   
        for gate in inv_c.queue:
            c.add(gate)
        #Esta "cola" es simplemente una lista de Python que almacena, una por una, todas 
        # las compuertas (gates) que le has ido añadiendo al circuito en el orden en que las programaste.

        for i in range(N):
            c.add(gates.M(i))
        circ = noise_model(c)

        result = circ(nshots=nshots)
        freq = result.frequencies()

        # Solo nos interesa P(|00..0⟩) — Eq. 1 del paper
        S_phi[k] = freq.get(state_000, 0) / nshots

    return circ, phi_values, S_phi




### MQC siulación con topología

def ghz_red_MQC(n, LAYERS, refocuse, nshots):
    """GHZ de n qubits sobre la topologia Red, raiz q1, profundidad minima (simulación ideal con qibo)."""

    nphis = np.arange(0, int(2 * n + 2))
    phi_values = np.pi * nphis / (n + 1)
    state_000 = '0' * n
    S_phi = np.zeros(len(phi_values))
    frecuencia = []

    for k, phi in enumerate(phi_values):
        c = Circuit(n)

        # 1. Creamos el estado GHZ
        c.add(gates.H(1))
        for layer in LAYERS[n]:
            for ctrl, targ in layer:
                c.add(gates.CNOT(ctrl, targ))

        # 2. Aplicamos puerta X
        if refocuse:
            for i in range(n):
                c.add(gates.X(i))

        # 3. Aplicamos la rotación RZ(phi) a cada qubit
        for i in range(n):
            c.add(gates.RZ(i, theta=phi))

        # 4. Desentrelazamos el estado GHZ
        for layer in reversed(LAYERS[n]):
            for ctrl, targ in layer:
                c.add(gates.CNOT(ctrl, targ))

        # 5. Aplicamos Hadamard en el qubit 1 y puertas de medición en todos los qubits
        c.add(gates.H(1))
        c.add(gates.M(*range(n)))

        # 6. Ejecutamos el circuito en simulación (ideal, sin ruido)
        result = c(nshots=nshots)
        freq = result.frequencies(binary=True)
        freq = dict(freq)  # convierte de Counter a dict plano
        frecuencia.append(freq)

        S_phi[k] = freq.get(state_000, 0) / nshots
    c.draw()
    print()
    print("S_phi:", S_phi)
    print("phi_values:", phi_values)
    print("freq:", frecuencia)
    print("n:", n)
    print("refocuse:", refocuse)

    return S_phi, frecuencia, phi_values


# 3. Frequency measurement

def Iq_DFFT(N, phi_values, S_phi):
    """
    DFT discreta exactamente como el paper Wei et al. 2019:
    I_q = (1/n) |Σ_j e^{iqφ_j} S(φ_j)|
    
    NO usar np.fft.fft porque asume espaciado uniforme en [0,2π)
    y los ángulos del paper no cumplen eso.
    """
    n = len(phi_values)

    # Calcula I_q para q = 0, 1, ..., N
    def Iq(q):
        return np.abs(np.sum(np.exp(1j * q * phi_values) * S_phi)) / n

    I0 = Iq(0)
    IN = Iq(N)

    return I0, IN




# ANALISIS DE DATOS

def calcular_fidelidades(path_json, path_salida=None):
    """Lee un JSON consolidado {config: {N: {fecha: {S, pop_post}}}} y
    calcula F=(P+C)/2 solo para las entradas que tienen pop_post.

    Devuelve una lista de dicts: config, N, fecha, C, P, F.
    Si path_salida se indica, tambien la guarda en ese JSON.
    """
    with open(path_json) as f:
        data = json.load(f)

    def Iq(q, S, phis, n):
        return np.abs(np.sum(np.exp(1j * q * phis) * S)) / n

    resultados = []
    for config, ndict in data.items():
        for N_str, datedict in ndict.items():
            N = int(N_str)
            for fecha, entry in datedict.items():
                pop_post = entry.get("pop_post")
                if pop_post is None:
                    continue

                S = np.array(entry["S"])
                n = len(S)
                phis = 2 * np.pi * np.arange(n) / n

                C = 2 * np.sqrt(Iq(N, S, phis, n))
                shots = sum(pop_post.values())
                P = (pop_post.get("0" * N, 0) + pop_post.get("1" * N, 0)) / shots
                F = 0.5 * (P + C)

                resultados.append(dict(config=config, N=N, fecha=fecha,
                                        C=C, P=P, F=F))

    if path_salida:
        with open(path_salida, "w") as f:
            json.dump(resultados, f, indent=2)

    return resultados


def graficar_fidelidades(resultados, save_dir=".", dpi=200):
    """Genera una grafica de barras de F por cada N presente en `resultados`.

    resultados: lista de dicts como los que devuelve calcular_fidelidades
                (o cargados desde el JSON guardado por esa funcion).
    """
    Ns = sorted({r["N"] for r in resultados})

    for N in Ns:
        datos = [r for r in resultados if r["N"] == N]
        datos.sort(key=lambda r: (r["config"], r["fecha"]))

        labels = [f"{r['config']}\n{r['fecha']}" for r in datos]
        valores = [r["F"] for r in datos]

        fig, ax = plt.subplots(figsize=(max(6, len(datos) * 1.3), 4))
        bars = ax.bar(labels, valores, color="steelblue")
        for bar, v in zip(bars, valores):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                    ha="center", fontsize=9)

        ax.axhline(0.5, ls="--", color="gray", lw=1)
        ax.text(0, 0.51, "GME threshold", fontsize=8, color="gray")
        ax.set_ylabel("F = (P + C) / 2")
        ax.set_title(f"Fidelity MQC — N = {N}")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=0, fontsize=8)
        plt.tight_layout()
        fig.savefig(f"{save_dir}/fidelidad_N{N}.png", dpi=dpi)
        plt.show()

def _unpack_pop(p):
    """Accepts either P or the (P, p0, p1) tuple returned by population_from_counts."""
    if isinstance(p, (tuple, list)):
        return float(p[0]), float(p[1]), float(p[2])
    return float(p), None, None


def graphics_mqc(N, phi_values, S_phi_noise, S_Ona, S_ona_f, pop_noise, pop_ona, pop_ona_f,
                  S_serial=None, pop_serial=None,
                  label_ona=r'Ona (with $\pi$-pulse)',
                  label_ona_f=r'Ona (without $\pi$-pulse)',
                  save_dir='.', dpi=300, nshots=None, write_report=True,
                  has_pop_post=False):

    save_dir = Path(save_dir) / datetime.now().strftime('%Y-%m-%d')
    save_dir.mkdir(parents=True, exist_ok=True)
    
    phi_fine = np.linspace(phi_values[0], phi_values[-1], 500)
    n = len(phi_values)

    S_ideal = 0.5 * (1 + np.cos(N * phi_values))
    S_ideal_cont = 0.5 * (1 + np.cos(N * phi_fine))

    P_noise, p0_noise, p1_noise = _unpack_pop(pop_noise)
    P_ona, p0_ona, p1_ona = _unpack_pop(pop_ona)
    P_ona_f, p0_ona_f, p1_ona_f = _unpack_pop(pop_ona_f)

    if pop_serial is not None:
        P_serial, p0_serial, p1_serial = _unpack_pop(pop_serial)
    else:
        P_serial, p0_serial, p1_serial = P_ona, p0_ona, p1_ona

    def Iq(q, phis, S_phi, n):
        return np.abs(np.sum(np.exp(1j * q * phis) * S_phi)) / n

    if N == 5:
        datasets = {
                'ideal': (phi_values, S_ideal, n, 1.0),
                'noise': (phi_values, S_phi_noise, n, P_noise),
                'ona':   (phi_values, S_Ona, n, P_ona),
                'ona_f': (phi_values, S_ona_f, n, P_ona_f),
                'serial': (phi_values, S_serial, n, P_serial)
                }
    else:
        datasets = {
                    'ideal': (phi_values, S_ideal, n, 1.0),
                    'noise': (phi_values, S_phi_noise, n, P_noise),
                    'ona':   (phi_values, S_Ona, n, P_ona),
                    'ona_f': (phi_values, S_ona_f, n, P_ona_f),
                    }

    results = {}
    for key, (phis, S, n_pts, P) in datasets.items():
        I0 = Iq(0, phis, S, n_pts)
        IN = Iq(N, phis, S, n_pts)
        C = 2 * np.sqrt(IN)
        results[key] = dict(I0=I0, IN=IN, P=P, C=C, F=0.5 * (P + C))

    q_values = np.arange(-(N + 1), N + 2)
    spectra = {key: [Iq(q, *datasets[key][:3]) for q in q_values] for key in datasets}

    print(f"N = {N}\n")
    console_items = [('noise', 'NOISY SIMULATION'),
                      ('ona', f'ONA ({label_ona})'),
                      ('ona_f', f'ONA ({label_ona_f})')]
    if N == 5:
        console_items.append(('serial', 'SERIAL CIRCUIT'))

    for key, name in console_items:
        r = results[key]
        print(name)
        print(f"I_0 = {r['I0']:.6f}  (ideal 0.5)")
        print(f"I_N = {r['IN']:.6f}  (ideal 0.25)")
        print(f"P   = {r['P']:.6f}  (ideal 1.0)")
        print(f"C   = {r['C']:.6f}  (ideal 1.0)")
        print(f"F   = {r['F']:.6f}  (ideal 1.0)\n")

    fig1 = plt.figure(figsize=(8, 4))
    plt.plot(phi_fine, S_ideal_cont, '--', color='gray', label='Ideal')
    plt.plot(phi_values, S_phi_noise, 'o-', color='green', label='Noisy simulation')
    plt.plot(phi_values, S_Ona, 'o-', color='steelblue', label=label_ona)
    plt.plot(phi_values, S_ona_f, 'o-', color='orange', label=label_ona_f)
    if N == 5:
        plt.plot(phi_values, S_serial, 'o-', color='purple', label='Serial circuit')
    plt.xlabel(r'$\phi$ (rad)')
    plt.ylabel(r'$S(\phi)$')
    plt.title(f'MQC signal — GHZ state, N={N}')
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    fig1.savefig(save_dir / f'MQC_signal_N{N}.png', dpi=dpi, bbox_inches='tight')
    plt.show()

    fig2 = plt.figure(figsize=(8, 4))
    plt.plot(q_values, spectra['ideal'], 'o--', color='gray', label='Ideal')
    plt.plot(q_values, spectra['noise'], 'o-', color='green', label='Noisy simulation')
    plt.plot(q_values, spectra['ona'], 'o-', color='steelblue', label=label_ona)
    plt.plot(q_values, spectra['ona_f'], 'o-', color='orange', label=label_ona_f)
    if N == 5:
        plt.plot(q_values, spectra['serial'], 'o-', color='purple', label='Serial circuit')
    plt.xlabel('Coherence order $q$')
    plt.ylabel('$|I_q|$')
    plt.title(f'MQC amplitudes — GHZ state, N={N}')
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    fig2.savefig(save_dir / f'MQC_amplitudes_N{N}.png', dpi=dpi, bbox_inches='tight')
    plt.show()

    if write_report:
        path = save_dir / 'MQC_results.txt'
        sub = '-' * 60

        write_sim_header = not path.exists()

        with open(path, 'a') as f:

            if write_sim_header:
                f.write('SIMULATION (reference values)\n')
                r = results['noise']
                f.write(f'{"I_0":>10}{"I_N":>10}{"P":>10}{"C":>10}{"F":>10}\n')
                f.write(f'{r["I0"]:10.4f}{r["IN"]:10.4f}{r["P"]:10.4f}{r["C"]:10.4f}{r["F"]:10.4f}\n')
                f.write(f'{sub}\n\n')

            f.write(f'N = {N}   |   {datetime.now():%Y-%m-%d %H:%M}\n\n')

            f.write(f'Con pi-pulse   (P source: {"pop_post" if has_pop_post else "fallback"})\n')
            r = results['ona']
            f.write(f'{"I_0":>10}{"I_N":>10}{"P":>10}{"C":>10}{"F":>10}\n')
            f.write(f'{r["I0"]:10.4f}{r["IN"]:10.4f}{r["P"]:10.4f}{r["C"]:10.4f}{r["F"]:10.4f}\n\n')

            f.write(f'Sin pi-pulse   (P source: {"pop_post" if has_pop_post else "fallback"})\n')
            r = results['ona_f']
            f.write(f'{"I_0":>10}{"I_N":>10}{"P":>10}{"C":>10}{"F":>10}\n')
            f.write(f'{r["I0"]:10.4f}{r["IN"]:10.4f}{r["P"]:10.4f}{r["C"]:10.4f}{r["F"]:10.4f}\n')

            f.write(f'{sub}\n\n')

        print(f'Report updated: {path}')





def consolidar_y_graficar(base, salida="mqc_consolidado.json", config="parallel_pi"):
    """Agrupa todos los JSON por config -> N -> fecha, los guarda y grafica."""
    out = {}
    for path in sorted(glob.glob(os.path.join(base, "*", "mqc_*.json"))):
        d = json.load(open(path))
        fecha = os.path.basename(os.path.dirname(path))
        out.setdefault(d["config"], {}).setdefault(str(d["n"]), {})[fecha] = {
            "S": d["S"],
            "pop_post": d.get("pop_post"),
            #"freq": d["freq"],
        }

    json.dump(out, open(salida, "w"), indent=2)

    for N in sorted(out.get(config, {})):
        plt.figure(figsize=(7, 4))
        for fecha, d in out[config][N].items():
            plt.plot(d["S"], 'o-', label=fecha)
        plt.legend()
        plt.xlabel(r'$\varphi$ index')
        plt.ylabel(r'$S(\varphi)$')
        plt.title(f'MQC signal — N={N}, {config}')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return out




def load_mqc(pattern="mqc_*.json"):
    """Lee todos los JSON de MQC y los indexa por (n, config)."""
    data = {}
    for path in sorted(glob.glob(pattern)):
        d = json.load(open(path))
        d["S"] = np.array(d["S"])
        data[(d["n"], d["config"])] = d
    return data






##### PARITY OSCILLATIONS

def parity_measurement(N, circuit, phi_values, nshots, noise=False,noise_model=None):
    parity = []
    for phi in phi_values:
        c = phase_rotation(N, circuit, phi)
        for i in range(N):
            c.add(gates.M(i))
        if noise:
            c = noise_model(c)
        result = c(nshots=nshots)

        par, impar = 0, 0
        for bitstring, count in result.frequencies().items():
            if bitstring.count('1') % 2 == 0:
                par += count
            else:
                impar += count
        parity.append((par - impar) / nshots)
    return np.array(parity)


def phi_grid(N):
    """Cada N tiene su propio barrido: 4N+1 puntos en [0, pi]."""
    return np.linspace(0, np.pi, 4*N + 1)

def phase_rotation(N, circuit, phi):
    c = copy.deepcopy(circuit)
    c.add([gates.RZ(i, theta=-phi) for i in range(N)])  # rotación Z con ángulo -φ??
    c.add([gates.RY(i, theta=-np.pi/2) for i in range(N)])  # rotación Y de -π/2 
    return c



def Iq(q, phi_values, parity):
    return np.abs(
        np.sum(parity * np.exp(1j * q * phi_values))
    ) / len(phi_values)


def consolidar_y_graficar_P(base, salida="parity_consolidado.json", config="parallel"):
    """Agrupa todos los JSON de parity por config -> N -> fecha, los guarda y grafica."""
    out = {}
    for path in sorted(glob.glob(os.path.join(base, "*", "parity_*.json"))):
        d = json.load(open(path))
        fecha = os.path.basename(os.path.dirname(path))

        pop = d.get("population", {})
        pop_pre = pop.get("pre", {})
        pop_post = pop.get("post", {})

        out.setdefault(d["config"], {}).setdefault(str(d["n"]), {})[fecha] = {
            "parity": d["parity"],
            "P_pre": pop_pre.get("P"),
            "P_post": pop_post.get("P"),
        }

    json.dump(out, open(salida, "w"), indent=2)

    for N in sorted(out.get(config, {})):
        n = int(N)
        phi = np.linspace(0, np.pi, 4*n + 1) / np.pi

        plt.figure(figsize=(7, 4))
        for fecha, d in out[config][N].items():
            plt.plot(phi, d["parity"], 'o-', label=fecha)
        plt.axhline(0, color='gray', lw=0.8)
        plt.legend()
        plt.xlabel(r'$\varphi/\pi$')
        plt.ylabel('Parity')
        plt.title(f'Parity oscillations — N={N}, {config}')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return out


def ideal_parity(phi, A, phi0, B, N):
    return A * np.cos(N * phi + phi0) + B


def plot_parity(Ni, phi_i, parity_i, parity_noise_i,parity_exp_par, parity_exp_ser=None):
    plt.figure(figsize=(7, 4))
    plt.plot(phi_i, parity_i, 'o-', label='ideal')
    plt.plot(phi_i, parity_noise_i, 'o-', label='noisy')
    plt.plot(phi_i, parity_exp_par,  'o-', label='exp_par')
    if Ni == 5:
        plt.plot(phi_i, parity_exp_ser,  'o-', label='exp_ser')
    plt.xlabel('Phi')
    plt.ylabel('Parity')
    plt.legend()
    plt.title(f"Parity Oscillations: {Ni}")
    plt.grid(True, alpha=0.3, linewidth=0.5, color='gray')
    plt.show()


def calcular_fidelidades_parity(path_json, path_salida=None):
    """Lee un JSON consolidado de paridad {config: {N: {fecha: {parity, P_pre, P_post}}}}
    y calcula F=(P+C)/2 solo para las entradas que tienen P_pre y P_post.

    C se extrae como el coeficiente de Fourier de la curva de paridad a la
    frecuencia N (protocolo estandar de oscilaciones de paridad), NO con la
    formula Iq de MQC.

    Devuelve una lista de dicts: config, N, fecha, C, P, F.
    Si path_salida se indica, tambien la guarda en ese JSON.
    """
    with open(path_json) as f:
        data = json.load(f)

    resultados = []
    for config, ndict in data.items():
        for N_str, datedict in ndict.items():
            N = int(N_str)
            for fecha, entry in datedict.items():
                P_pre = entry.get("P_pre")
                P_post = entry.get("P_post")
                if P_pre is None or P_post is None:
                    continue  # sin poblacion completa, no se calcula F

                parity = np.array(entry["parity"])
                M = len(parity)
                phis = np.linspace(0, np.pi, M)

                IN = np.abs(np.sum(parity * np.exp(-1j * N * phis))) / M
                C = 2 * IN

                P = 0.5 * (P_pre + P_post)
                F = 0.5 * (P + C)

                resultados.append(dict(config=config, N=N, fecha=fecha,
                                        C=C, P=P, F=F))

    if path_salida:
        with open(path_salida, "w") as f:
            json.dump(resultados, f, indent=2)

    return resultados


def graficar_fidelidades_parity(resultados, save_dir=".", dpi=200):
    """Genera una grafica de barras de F por cada N presente en `resultados`."""
    Ns = sorted({r["N"] for r in resultados})

    for N in Ns:
        datos = [r for r in resultados if r["N"] == N]
        datos.sort(key=lambda r: (r["config"], r["fecha"]))

        labels = [f"{r['config']}\n{r['fecha']}" for r in datos]
        valores = [r["F"] for r in datos]

        fig, ax = plt.subplots(figsize=(max(6, len(datos) * 1.3), 4))
        bars = ax.bar(labels, valores, color="darkorange")
        for bar, v in zip(bars, valores):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                    ha="center", fontsize=9)

        ax.axhline(0.5, ls="--", color="gray", lw=1)
        ax.text(0, 0.51, "GME threshold", fontsize=8, color="gray")
        ax.set_ylabel("F = (P + C) / 2")
        ax.set_title(f"Fidelity - Parity Oscillation — N = {N}")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=0, fontsize=8)
        plt.tight_layout()
        fig.savefig(f"{save_dir}/fidelidad_parity_N{N}.png", dpi=dpi)
        plt.show()










#### CKA PROTOCOL

## SIMULATION

def CKA(N, rounds, p_e, seed=63, noise=False, noise_model=None):
    qubits = list(range(N))  
    M = rounds
    rng = np.random.default_rng(seed=seed)
    prekey = rng.choice([0, 1], size=M, p=[1 - p_e, p_e])   # 0 = KG (Z), 1 = PE (X)
    

    A = []
    A_pe = []
    B = [[] for _ in range(N - 1)] # lista de listas
    B_pe = [[] for _ in range(N - 1)]


    for t in range(M):                      
        c, _ = GHZ_9q(N, density_matrix=True)
        if prekey[t] == 1:                  # PE -> base X
            for q in qubits:                # ← 'q', ya no 'i'
                c.add(gates.H(q))
        for i in range(len(qubits)):
            c.add(gates.M(i))
        if noise==True:
            ci = noise_model(c)
            bit = ci(nshots=1).samples()[0]

        else:
            bit = c(nshots=1).samples()[0]

        if prekey[t] == 1:                  # ← reparto directo, sin pop
            A_pe.append(int(bit[0]))
            for j in range(1, N):
                B_pe[j - 1].append(int(bit[j]))
        else:
            A.append(int(bit[0]))
            for j in range(1, N):
                B[j - 1].append(int(bit[j]))


    return np.array(A), np.array(B), np.array(A_pe), np.array(B_pe), prekey # ← prekey imprescindible


def h(q):
    if q <= 0 or q >= 1:
        return 0.0
    return -q * np.log2(q) - (1 - q) * np.log2(1 - q)

def parity_QX(A_pe, B_pe):
    bits = np.vstack([A_pe, B_pe])          # (N, m)
    par  = bits.sum(axis=0) % 2             # (m,) paridad por ronda
    X_N  = (1 - 2*par).mean()  
    QX = (1 - X_N) / 2              # <X^N> = media de +1/-1
    return QX              


## FORMAS DE CALCULAR Q_ABi

def Q_AB(A,B,Ape,seed=63):
    roundsZ=len(A)
    bobs = B.shape[0]
    m = len(Ape)

    rng = np.random.default_rng(seed)
    idx = rng.choice(roundsZ, size=m, replace=False)
    Asub = A[idx]
    Bsub = [B[i][idx] for i in range(bobs)]

    Q = [] 
    
    for bob in range(bobs):
        q = 0
        for bit in range(m):
            if int(Asub[bit]) != int(Bsub[bob][bit]):
                q += 1
        Q.append(q/m)       

    return Q

def Q_AB_total(A,B):
    L=len(A)
    bobs = B.shape[0]
    Q = []
    
    for bob in range(bobs):
        q = 0
        for bit in range(L):
            if int(A[bit]) != int(B[bob][bit]):
                q += 1
        Q.append(q/L)       

    return Q

def qber_ab(A, B, rng):
    """m = len(A)//3 rondas PE en posición aleatoria. Q = |Za ⊕ Zi| / m (escalar)."""
    L = len(A)
    m = L // 3
    idx = rng.choice(L, size=m, replace=False)
        

    a_pe = np.asarray(A[idx])
    b_pe = np.asarray(B[idx])

    Za = 1 - 2*a_pe
    Zi = 1 - 2*b_pe

    return int(np.count_nonzero(Za * Zi == -1)) / m


def load_cka(ruta):
    with open(ruta) as f:
        d = json.load(f)
    for k in ("A", "B", "A_pe", "B_pe", "prekey"):
        d[k] = np.array(d[k], dtype=np.int8)
    return d


def key_rate(Q_X, Q_AB_list):
    """r_inf = 1 - h(Q_X) - max_i h(Q_AB_i)."""
    return 1 - h(Q_X) - max(h(q) for q in Q_AB_list)

def key_rate_bound(Q_X, Q_AB_list):
    return 1 - h(Q_X) - min(h(q) for q in Q_AB_list)


## Automatización del analisis

def process_all(base_path):
    results = {}  # {N: {carpeta: [valores]}}
    for file in sorted(base_path.rglob("cka_*.json*")):
        abrir = gzip.open if file.suffix == ".gz" else open
        with abrir(file, "rt") as f:
            d = json.load(f)
        A = np.array(d["A"], dtype=np.int8)
        B = np.array(d["B"], dtype=np.int8)
        A_pe = np.array(d["A_pe"], dtype=np.int8)
        B_pe = np.array(d["B_pe"], dtype=np.int8)
        N = d["n"]
        assert B.shape == tuple(d.get("shape_B", B.shape)), f"shape mismatch: {file}"
        assert B.shape[0] == N - 1, f"B tiene {B.shape[0]} filas pero N={N}: {file}"
        assert A.shape[0] == B.shape[1], f"A y B descuadran en rondas: {file}"
        carpeta = file.parent.name  # ej: "18-08-morning"
        Qx = parity_QX(A_pe, B_pe)
        Qab = Q_AB(A, B, A_pe)
        r = key_rate(Qx, Qab)
        r_min = key_rate_bound(Qx, Qab)
        entry = {"file": file.name, "Qx": float(Qx),
                 "Qab": [float(q) for q in Qab], "r": float(r), "r_min": float(r_min),
                 "p_e": d.get("p_e"), "seed": d.get("seed"), "config": d.get("config"),
                 "rounds": d.get("rounds")}
        results.setdefault(N, {}).setdefault(carpeta, []).append(entry)
    return results


def escribir_tablas(results, out_path):
    por_carpeta = {}
    for N in results:
        for carpeta, runs in results[N].items():
            for run in runs:
                por_carpeta.setdefault(carpeta, {})[N] = run

    with open(out_path, "w") as f:
        for carpeta, por_N in por_carpeta.items():
            Ns = sorted(por_N.keys(), key=int)

            f.write(f"Run: {carpeta}\n")
            f.write(f"{'':<10}" + "".join(f"N={N:<10}" for N in Ns) + "\n")
            f.write(f"{'Qx':<10}" + "".join(f"{por_N[N]['Qx']:<12.4f}" for N in Ns) + "\n")

            max_bobs = max(len(por_N[N]["Qab"]) for N in Ns)
            for i in range(max_bobs):
                row = f"{'Qab_'+str(i+1):<10}"
                for N in Ns:
                    qab = por_N[N]["Qab"]
                    val = f"{qab[i]:.4f}" if i < len(qab) else "-"
                    row += f"{val:<12}"
                f.write(row + "\n")

            f.write(f"{'r':<10}" + "".join(f"{por_N[N]['r']:<12.4f}" for N in Ns) + "\n")
            f.write("-" * 50 + "\n")


def graficar_key_rates(json_path, out_path):
    with open(json_path) as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, N in zip(axes, sorted(results.keys(), key=int)):
        x_offset = 0
        for carpeta, runs in results[N].items():
            rates = [run["r"] for run in runs]
            rates_min = [run["r_min"] for run in runs]
            xs = list(range(x_offset, x_offset + len(rates)))

            sc = ax.scatter(xs, rates, marker="o", s=20, label=carpeta)
            color = sc.get_facecolor()[0]

            ax.scatter(xs, rates_min, marker="x", s=20, color=color)
            for x, r, rmin in zip(xs, rates, rates_min):
                ax.plot([x, x], [r, rmin], color=color, linewidth=0.8, alpha=0.6)

            x_offset += len(rates)

        ax.axhline(0.0, linestyle="--", linewidth=1.0, color="k", zorder=0)

        # marcadores explicativos en negro, para leyenda
        ax.scatter([], [], marker="o", s=20, color="k", label=r"$r$ (min)")
        ax.scatter([], [], marker="x", s=20, color="k", label=r"$r (max)$")

        ax.set_title(rf"$N = {N}$")
        ax.set_xlabel("Run index")
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.legend(frameon=False, fontsize=7)

    axes[0].set_ylabel(r"Key rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.show()



def pe():
    base = Path("/mnt/c/Users/Usuario/Desktop/TFM_Vera/PE_archivos")
    fig_dir = Path("/home/veraajm/TFM_Vera/general_pipe/figuras/keyRates")
    fig_dir.mkdir(parents=True, exist_ok=True)
    malas = {"2026-08-17"}
    rutas = sorted(r for r in base.rglob("pe_*.json*") if r.parent.name not in malas)

    def cargar(ruta):
        abrir = gzip.open if ruta.suffix == ".gz" else open
        with abrir(ruta, "rt") as f:
            return json.load(f)

    filas = []
    for ruta in rutas:
        d = cargar(ruta)
        A = np.asarray(d["A"], dtype=np.int8)
        B = np.asarray(d["B"], dtype=np.int8)
        A_pe = np.asarray(d["A_pe"], dtype=np.int8)
        B_pe = np.asarray(d["B_pe"], dtype=np.int8)
        Qx = parity_QX(A_pe, B_pe)
        Qab = Q_AB(A, B, A_pe)
        filas.append({"carpeta": ruta.parent.name, "N": d["n"], "config": d.get("config"),
                    "p_e": d["p_e"], "seed": d.get("seed"), "rounds": d.get("rounds"),
                    "file": ruta.name, "Qx": float(Qx), "r": float(key_rate(Qx, Qab))})

    ## Diagnostico: que hay dentro de cada carpeta
    for carpeta in sorted({f["carpeta"] for f in filas}):
        sub = [f for f in filas if f["carpeta"] == carpeta]
        print(f"\n{carpeta}: {len(sub)} runs")
        print("  combos (N, config, rounds):", collections.Counter((f["N"], f["config"], f["rounds"]) for f in sub))
        dup = {p: c for p, c in collections.Counter(f["p_e"] for f in sub).items() if c > 1}
        if dup:
            print("  p_e repetidos:", dup)
            for p in sorted(dup):
                for f in sorted(sub, key=lambda x: x["file"]):
                    if f["p_e"] == p:
                        print(f"    p_e={p}  N={f['N']}  {f['config']}  seed={f['seed']}  r={f['r']:+.4f}  {f['file']}")

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for carpeta in sorted({f["carpeta"] for f in filas}):
        sub = sorted((f for f in filas if f["carpeta"] == carpeta), key=lambda f: f["p_e"])
        ax.plot([f["p_e"] for f in sub], [f["r"] for f in sub], "o-", label=carpeta)
    ax.axhline(0.0, ls=":", lw=0.8, color="k")
    ax.set_xlabel(r"Parameter-estimation probability $p_e$")
    ax.set_ylabel(r"Asymptotic secret key rate $r_\infty$")
    ax.legend(frameon=False, title="Session")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "key_rate_vs_pe_by_session.pdf")
    return





def Lrounds():
    base = Path("/mnt/c/Users/Usuario/Desktop/TFM_Vera/n3_difRounds_archivos")
    fig_dir = Path("/home/veraajm/TFM_Vera/general_pipe/figuras/keyRates")
    fig_dir.mkdir(parents=True, exist_ok=True)

    def cargar(ruta):
        abrir = gzip.open if ruta.suffix == ".gz" else open
        with abrir(ruta, "rt") as f:
            return json.load(f)

    filas, fallos = [], []
    for ruta in sorted(r for r in base.rglob("cka_*.json*") if r.is_file()):
        rel = ruta.relative_to(base)
        sesion = rel.parts[0] if len(rel.parts) > 1 else "(raiz)"
        try:
            d = cargar(ruta)
            A = np.asarray(d["A"], dtype=np.int8)
            B = np.asarray(d["B"], dtype=np.int8)
            A_pe = np.asarray(d["A_pe"], dtype=np.int8)
            B_pe = np.asarray(d["B_pe"], dtype=np.int8)
            if B.shape[0] != d["n"] - 1 or B.shape[1] != A.shape[0]:
                raise ValueError(f"shapes A={A.shape} B={B.shape} N={d['n']}")
            Qx = parity_QX(A_pe, B_pe)
            Qab = Q_AB(A, B, A_pe)
            filas.append({"carpeta": sesion, "config": d.get("config"),
                        "rounds": d["rounds"], "p_e": d.get("p_e"), "seed": d.get("seed"),
                        "file": ruta.name, "Qx": float(Qx), "Qab_max": float(np.max(Qab)),
                        "r": float(key_rate(Qx, Qab))})
        except Exception as e:
            fallos.append((str(rel), repr(e)))
    print(f"OK: {len(filas)}   Fallos: {len(fallos)}")
    for nombre, err in fallos:
        print(f"  {nombre}: {err}")
    print("Sesiones:", collections.Counter(f["carpeta"] for f in filas))

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for carpeta in sorted({f["carpeta"] for f in filas}):
        sub = sorted((f for f in filas if f["carpeta"] == carpeta), key=lambda f: f["rounds"])
        L = np.array([f["rounds"] for f in sub])
        r = np.array([f["r"] for f in sub])
        ax.plot(L, r, "o-", label=carpeta)
        print(f"{carpeta}: L={L.tolist()}  r={np.round(r, 4).tolist()}")
    ax.axhline(0.0, ls=":", lw=0.8, color="k")
    ax.set_xscale("log")
    ax.set_xlabel(r"Block length $L$ (rounds)")
    ax.set_ylabel(r"Asymptotic secret key rate $r_\infty$")
    ax.set_title(r"$N=3$, parallel configuration")
    ax.legend(frameon=False, title="Session")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(fig_dir / "key_rate_vs_L_all_sessions.pdf")
    np.savez(fig_dir / "key_rate_vs_L_all_sessions.npz",
            carpeta=np.array([f["carpeta"] for f in filas]),
            L=np.array([f["rounds"] for f in filas]),
            r=np.array([f["r"] for f in filas]),
            Qx=np.array([f["Qx"] for f in filas]),
            Qab_max=np.array([f["Qab_max"] for f in filas]))


def sameRounds(L, base):
    TS_PATTERN = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{6})\.json")
    fig_dir = Path(f"/home/veraajm/TFM_Vera/general_pipe/figuras/keyRates_{L}")
    fig_dir.mkdir(parents=True, exist_ok=True)

    def cargar(ruta):
        abrir = gzip.open if ruta.suffix == ".gz" else open
        with abrir(ruta, "rt") as f:
            return json.load(f)

    filas = []
    for ruta in sorted(r for r in base.rglob("cka_*.json*") if r.is_file()):
        d = cargar(ruta)
        A = np.asarray(d["A"], dtype=np.int8)
        B = np.asarray(d["B"], dtype=np.int8)
        A_pe = np.asarray(d["A_pe"], dtype=np.int8)
        B_pe = np.asarray(d["B_pe"], dtype=np.int8)

        Qx = parity_QX(A_pe, B_pe)
        Qab = Q_AB(A, B, A_pe)
        r = key_rate(Qx, Qab)

        m = TS_PATTERN.search(ruta.name)
        label = m.group(1)[5:] + "\n" + m.group(2)[:2] + ":" + m.group(2)[2:4] if m else ruta.name

        filas.append({"file": ruta.name, "r": r, "label": label})
        print(f"{ruta.name}: r = {r:.4f}")

    run_index = np.arange(1, len(filas) + 1)
    r_vals = np.array([f["r"] for f in filas])
    labels = [f["label"] for f in filas]

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(run_index, r_vals, "o")
    ax.axhline(0.0, ls=":", lw=0.8, color="k")
    ax.set_xticks(run_index)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Execution date / time")
    ax.set_ylabel(r"Asymptotic secret key rate $r_\infty$")
    ax.set_title(f"$N=3$, $L={L}$ rounds (repeated executions)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "key_rate_vs_run_index.pdf")

    return filas