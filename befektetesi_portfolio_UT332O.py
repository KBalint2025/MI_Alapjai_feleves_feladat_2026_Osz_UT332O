# -*- coding: utf-8 -*-
"""
Befektetési portfólió optimalizálása genetikus algoritmussal
Feladat: 25 millió Ft tőke elosztása pontosan 8 különböző befektetési eszközbe
         a 25 választható termék közül, az 1 éves várható hozam maximalizálásával.
Készítette: Kenderes Bálint (Miskolci Egyetem, GTK)
"""

import random
import numpy as np
import matplotlib.pyplot as plt

# 25 választható befektetési termék:
# (Megnevezés, Kategória, Tőkeigény [millió Ft], Várható éves hozam [%])
RAW_ITEMS = [
    ("Magyar Állampapír Plusz (MÁP+)", "Állampapír", 3.0, 4.2),
    ("Prémium Magyar Állampapír (PMÁP)", "Állampapír", 4.0, 5.5),
    ("Diszkont Kincstárjegy (DKJ 12M)", "Állampapír", 2.0, 3.8),
    ("Fix Magyar Állampapír (FixMÁP)", "Állampapír", 3.5, 4.5),
    ("Bónusz Magyar Állampapír (BMÁP)", "Állampapír", 3.0, 4.8),
    ("OTP Likviditási Befektetési Jegy", "Banki bef. jegy", 2.0, 3.5),
    ("K&H Rövid Kötvény Alap", "Banki bef. jegy", 2.5, 3.8),
    ("Erste Ingatlan Befektetési Jegy", "Banki bef. jegy", 3.5, 6.2),
    ("Raiffeisen Vegyes Alap", "Banki bef. jegy", 2.5, 5.0),
    ("S&P 500 Indexkövető ETF", "ETF", 4.0, 12.0),
    ("MSCI World Globális ETF", "ETF", 3.5, 11.2),
    ("NASDAQ-100 Technológiai ETF", "ETF", 4.5, 16.5),
    ("Európai Zöld Energia ETF", "ETF", 2.5, 8.5),
    ("Arany Fizikai Fedezetű ETC", "Árupiac / ETC", 2.0, 7.0),
    ("Amerikai Tech Részvénykosár (AI/Cloud)", "Részvény", 5.0, 20.0),
    ("Globális Indexáló Részvényportfólió", "Részvény", 4.0, 15.0),
    ("Osztalékfizető Blue-Chip Részvények", "Részvény", 3.5, 11.0),
    ("Magyar BUX Nagypapír Kosár", "Részvény", 3.0, 12.5),
    ("Egészségügyi és Gyógyszeripari Részvény", "Részvény", 3.0, 13.0),
    ("Kockázatos Feltörekvő Piaci Részvény", "Magas kockázat", 3.0, -5.0),
    ("Spekulatív Kripto-kapcsolt Részvény", "Magas kockázat", 2.5, -3.5),
    ("Vállalati Kötvény Kosár (Befektetési kat.)", "Vállalati kötvény", 3.0, 6.5),
    ("Euró Vállalati Rövid Kötvény", "Vállalati kötvény", 2.5, 5.8),
    ("Látra szóló bankbetét / Készpénz", "Készpénz", 2.0, -2.0),
    ("Deviza Pénzpiaci Számla (EUR)", "Pénzpiaci", 2.5, 2.8),
]

PRODUCTS = []
for idx in range(len(RAW_ITEMS)):
    name, cat, cost, rate = RAW_ITEMS[idx]
    PRODUCTS.append({
        "id": idx,
        "name": name,
        "cat": cat,
        "cost": cost,
        "rate": rate,
        "profit": round(cost * (rate / 100.0), 4),
    })

MAX_BUDGET = 25.0   # Rendelkezésre álló tőke (millió Ft)
PORTFOLIO_SIZE = 8  # Diverzifikációs előírás: 8 különböző termék


def init_population(pop_size, num_items, k_len):
   #Kezdeti populáció létrehozása ismétlésmentes 8 elemű kromoszómákkal.
    population = []
    for _ in range(pop_size):
        chrom = random.sample(range(num_items), k_len)
        population.append(chrom)
    return population


def calculate_fitness(chrom):
   #Fitneszfüggvény: 1 éves forintosított hozam (M Ft), ha teljesül a tőke- és diverzifikációs korlát.
    if len(set(chrom)) != PORTFOLIO_SIZE:
        return 0.0
    total_cost = 0.0
    total_profit = 0.0
    for i in chrom:
        total_cost += PRODUCTS[i]["cost"]
        total_profit += PRODUCTS[i]["profit"]
    if total_cost > MAX_BUDGET:
        return 0.0
    if total_profit < 0:
        return 0.0
    return round(total_profit, 4)


def tournament_selection(population, scores, k=3):
    #Versenyeztetéses szelekció k véletlenszerű jelölt közül.
    candidates = random.sample(range(len(population)), k)
    best_idx = candidates[0]
    for idx in candidates:
        if scores[idx] > scores[best_idx]:
            best_idx = idx
    return list(population[best_idx])


def order_crossover(parent1, parent2, crossover_rate=0.85):
    #Order Crossover (OX): megőrzi az elemek egyediségét (nincs duplikált befektetési termék).
    if random.random() > crossover_rate:
        return list(parent1), list(parent2)
    size = len(parent1)
    points = random.sample(range(size), 2)
    if points[0] > points[1]:
        p1, p2 = points[1], points[0]
    else:
        p1, p2 = points[0], points[1]

    def build_child(a, b):
        child = [None] * size
        for i in range(p1, p2):
            child[i] = a[i]
        remaining = []
        for gene in b:
            if gene not in child:
                remaining.append(gene)
        pos = 0
        for i in range(size):
            if child[i] is None:
                child[i] = remaining[pos]
                pos += 1
        return child

    return build_child(parent1, parent2), build_child(parent2, parent1)


def mutate(chrom, mutation_rate, num_items):
    #Génmutáció: adott valószínűséggel lecserél egy terméket egy még nem választottra.
    chrom = list(chrom)
    for i in range(len(chrom)):
        if random.random() < mutation_rate:
            pool = []
            for x in range(num_items):
                if x not in chrom:
                    pool.append(x)
            if len(pool) > 0:
                chrom[i] = random.choice(pool)
    return chrom


def run_ga(pop_size=40, generations=120, mutation_rate=0.05, crossover_rate=0.85, elitism=2, seed=42):
    #A genetikus algoritmus fő ciklusa.
    random.seed(seed)
    np.random.seed(seed)
    population = init_population(pop_size, len(PRODUCTS), PORTFOLIO_SIZE)
    best_history = []

    for _ in range(generations):
        scores = []
        for ind in population:
            scores.append(calculate_fitness(ind))
        best_history.append(max(scores))

        # Elitizmus: a legjobb egyedek automatikus továbbvitele
        ranked = sorted(range(len(population)), key=lambda i: scores[i], reverse=True)
        new_population = []
        for i in ranked[:elitism]:
            new_population.append(list(population[i]))

        while len(new_population) < pop_size:
            p1 = tournament_selection(population, scores, k=3)
            p2 = tournament_selection(population, scores, k=3)
            c1, c2 = order_crossover(p1, p2, crossover_rate)
            c1 = mutate(c1, mutation_rate, len(PRODUCTS))
            c2 = mutate(c2, mutation_rate, len(PRODUCTS))
            new_population.append(c1)
            if len(new_population) < pop_size:
                new_population.append(c2)

        population = new_population

    final_scores = []
    for ind in population:
        final_scores.append(calculate_fitness(ind))
    best_idx = 0
    for i in range(len(final_scores)):
        if final_scores[i] > final_scores[best_idx]:
            best_idx = i
    return sorted(population[best_idx]), final_scores[best_idx], best_history


def find_exact_optimum(num_items, budget):
   #Elméleti optimum meghatározása 8 egymásba ágyazott for ciklussal.
    best_profit = -1.0
    best_comb = []
    for i0 in range(num_items - 7):
        for i1 in range(i0 + 1, num_items - 6):
            for i2 in range(i1 + 1, num_items - 5):
                for i3 in range(i2 + 1, num_items - 4):
                    for i4 in range(i3 + 1, num_items - 3):
                        for i5 in range(i4 + 1, num_items - 2):
                            for i6 in range(i5 + 1, num_items - 1):
                                for i7 in range(i6 + 1, num_items):
                                    comb = [i0, i1, i2, i3, i4, i5, i6, i7]
                                    total_cost = 0.0
                                    total_profit = 0.0
                                    for idx in comb:
                                        total_cost += PRODUCTS[idx]["cost"]
                                        total_profit += PRODUCTS[idx]["profit"]
                                    if total_cost <= budget and total_profit > best_profit:
                                        best_profit = total_profit
                                        best_comb = comb
    return round(best_profit, 4), best_comb


if __name__ == "__main__":
    experiments = [
        {"label": "1. kísérlet (Pop=20, Mut=0.02)", "pop": 20, "mut": 0.02, "gen": 120},
        {"label": "2. kísérlet (Pop=40, Mut=0.05)", "pop": 40, "mut": 0.05, "gen": 120},
        {"label": "3. kísérlet (Pop=60, Mut=0.10)", "pop": 60, "mut": 0.10, "gen": 120},
        {"label": "4. kísérlet (Pop=80, Mut=0.20)", "pop": 80, "mut": 0.20, "gen": 120},
    ]

    print("=== BEFEKTETÉSI PORTFÓLIÓ OPTIMALIZÁLÁS (GA) ===")
    all_runs = []
    for exp in experiments:
        best_c, best_f, hist = run_ga(
            pop_size=exp["pop"], generations=exp["gen"], mutation_rate=exp["mut"], seed=42
        )
        cost = 0.0
        for i in best_c:
            cost += PRODUCTS[i]["cost"]
        all_runs.append((exp["label"], best_c, best_f, cost, hist))
        print(f"{exp['label']}: Hozam = {best_f:.4f} M Ft ({best_f*1000:.1f} ezer Ft), Befektetett tőke = {cost:.2f} M Ft")

    # Egzakt ellenőrzés teljes bejárással (sima for ciklusokkal)
    exact_profit, exact_comb = find_exact_optimum(len(PRODUCTS), MAX_BUDGET)
    print(f"\nElméleti globális optimum: {exact_profit:.4f} M Ft")
    print("Optimális 8 elemű portfólió:")
    for idx in exact_comb:
        p = PRODUCTS[idx]
        print(f"  - [{p['id']:2d}] {p['name']} | Tőke: {p['cost']:.1f} M Ft | Hozam: {p['rate']:.1f}% ({p['profit']*1000:.0f} eFt)")

# Grafikonok generálása és mentése
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    # 1. ábra: Konvergenciagörbék
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=300)
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
    for idx in range(len(all_runs)):
        label, _, _, _, hist = all_runs[idx]
        ax.plot(range(1, len(hist) + 1), hist, label=label, linewidth=1.8, color=colors[idx])

    ax.axhline(exact_profit, color="black", linestyle="--", linewidth=1.2,
               label=f"Elméleti optimum ({exact_profit:.3f} M Ft)")
    ax.set_title("A genetikus algoritmus konvergenciája különböző paraméterek mellett", fontsize=10,
                 fontweight="bold")
    ax.set_xlabel("Generációk száma", fontsize=9)
    ax.set_ylabel("Legjobb fitnesz – Éves hozam (millió Ft)", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("ga_konvergencia.png", dpi=300)
    plt.close()

    # 2. ábra: A nyertes portfólió (2. kísérlet) összetétele
    best_run_chrom = all_runs[1][1]
    best_run_profit = all_runs[1][2]
    winner_items = []
    for i in best_run_chrom:
        winner_items.append(PRODUCTS[i])
    winner_items.sort(key=lambda x: x["profit"], reverse=True)

    names_short = []
    costs_w = []
    profits_w = []
    for item in winner_items:
        short = item["name"][:24] + ("..." if len(item["name"]) > 24 else "")
        names_short.append(short)
        costs_w.append(item["cost"])
        profits_w.append(item["profit"] * 1000)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=300)
    y_pos = np.arange(len(winner_items))

    ax1.barh(y_pos, costs_w, color="#2b5c8f")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names_short, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Befektetett tőke (millió Ft)", fontsize=8.5)
    ax1.set_title("Tőkeallokáció (Össz: 25,0 M Ft)", fontsize=9, fontweight="bold")
    for i in range(len(costs_w)):
        ax1.text(costs_w[i] + 0.1, i, f"{costs_w[i]:.1f} M", va="center", fontsize=7)
    ax1.set_xlim(0, max(costs_w) + 1.2)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    ax2.barh(y_pos, profits_w, color="#2e8b57")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(winner_items))
    ax2.invert_yaxis()
    ax2.set_xlabel("Várható 1 éves hozam (ezer Ft)", fontsize=8.5)
    ax2.set_title(f"Éves hozam (Össz: {best_run_profit * 1000:.1f} ezer Ft)", fontsize=9, fontweight="bold")
    for i in range(len(profits_w)):
        ax2.text(profits_w[i] + 15, i, f"{profits_w[i]:.0f} eFt", va="center", fontsize=7)
    ax2.set_xlim(0, max(profits_w) + 220)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("ga_portfolio_osszetetel.png", dpi=300)
    plt.close()