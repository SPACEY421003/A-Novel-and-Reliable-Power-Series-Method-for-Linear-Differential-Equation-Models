import numpy as np
import matplotlib.pyplot as plt
from decimal import Decimal, getcontext
import time
import warnings
from scipy import stats # 用于线性拟合计算斜率

warnings.filterwarnings('ignore')

# ==========================================
# 【核心计算函数】(保持不变)
# ==========================================

def to_dec(val):
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))

def compute_wronskian_decimal(omega_val, beta_val, alpha_val, n_terms, precision):
    old_prec = getcontext().prec
    getcontext().prec = precision
    
    try:
        omega = to_dec(omega_val)
        beta = to_dec(beta_val)
        alpha = to_dec(alpha_val)
        
        M = n_terms + 10
        a1 = [Decimal(0)] * M
        a2 = [Decimal(0)] * M
        
        a1[2] = to_dec(0.5)
        a2[3] = to_dec(1.0) / to_dec(6.0)

        for n in range(n_terms + 1):
            n_d = to_dec(n)
            d2 = (n_d + 4) * (n_d + 3)
            d3 = d2 * (n_d + 2)
            d4 = d3 * (n_d + 1)
            
            term1 = ((alpha + beta) * a1[n+2]) / d2
            term2 = (beta * (n_d + 1) * a1[n+1]) / d3
            term3 = ((omega ** 2) * a1[n]) / d4
            a1[n+4] = term1 - term2 + term3
            
            term1_b = ((alpha + beta) * a2[n+2]) / d2
            term2_b = (beta * (n_d + 1) * a2[n+1]) / d3
            term3_b = ((omega ** 2) * a2[n]) / d4
            a2[n+4] = term1_b - term2_b + term3_b

        y1_dd = y2_dd = y1_ddd = y2_ddd = Decimal(0)
        
        for n in range(2, M):
            n_d = to_dec(n)
            c2 = n_d * (n_d - 1)
            y1_dd += c2 * a1[n]
            y2_dd += c2 * a2[n]
            if n >= 3:
                c3 = n_d * (n_d - 1) * (n_d - 2)
                y1_ddd += c3 * a1[n]
                y2_ddd += c3 * a2[n]

        ww = y1_dd * y2_ddd - y2_dd * y1_ddd
        res = float(ww)
        getcontext().prec = old_prec
        return res
    
    except Exception as e:
        getcontext().prec = old_prec
        return np.nan

def find_roots_for_beta(beta_val, alpha_val, n_terms, precision, max_omega=2000, num_modes=4):
    scan_max = max_omega if beta_val < 5000 else max_omega * 2.5
    scan_points = 300 if beta_val < 5000 else 500
    
    omega_vals = np.linspace(0, scan_max, scan_points)
    ww_vals = []
    
    for w in omega_vals:
        ww_vals.append(compute_wronskian_decimal(w, beta_val, alpha_val, n_terms, precision))
    
    ww_vals = np.array(ww_vals)
    roots = []
    
    for i in range(len(omega_vals) - 1):
        if len(roots) >= num_modes:
            break
        y1, y2 = ww_vals[i], ww_vals[i+1]
        if np.isnan(y1) or np.isnan(y2): continue
        
        if y1 * y2 < 0:
            a, b = omega_vals[i], omega_vals[i+1]
            for _ in range(50):
                c = (a + b) / 2
                fc = compute_wronskian_decimal(c, beta_val, alpha_val, n_terms, precision)
                if np.isnan(fc): break
                if y1 * fc < 0:
                    b = c
                    y2 = fc
                else:
                    a = c
                    y1 = fc
            roots.append((a+b)/2)
            
    return roots

# ==========================================
# 【主程序：Beta 扫描 + Log-Log 分析】
# ==========================================
if __name__ == "__main__":
    print("="*70)
    print("Parametric Study: Natural Frequencies vs. Beta (with Log-Log Analysis)")
    print("="*70)
    
    # 1. 定义 Beta 扫描序列 (为了 Log-Log 图好看，低值区多用对数间隔)
    beta_log = np.logspace(2, 5, 40) # 从 10 到 20000 (10^4.3)，对数分布更均匀
    beta_scan = np.unique(np.sort(beta_log))
    
    modes_results = [[], [], [], []] 
    valid_betas = []
    
    alpha_val = 0.0
    target_modes = 4
    
    print(f"Scanning {len(beta_scan)} beta values...")
    
    start_total = time.time()
    
    try:
        from tqdm import tqdm
        iterator = tqdm(beta_scan, desc="Processing Beta")
    except ImportError:
        iterator = beta_scan

    for beta in iterator:
        # 自适应策略
        if beta < 500:
            n_terms, precision = 200, 50
        elif beta < 2000:
            n_terms, precision = 500, 100
        elif beta < 8000:
            n_terms, precision = 800, 150
        else:
            n_terms, precision = 1100, 200
            
        roots = find_roots_for_beta(beta, alpha_val, n_terms, precision, num_modes=target_modes)
        
        current_freqs = [np.nan] * target_modes
        for i, r in enumerate(roots):
            if i < target_modes:
                current_freqs[i] = r
        
        valid_betas.append(beta)
        for i in range(target_modes):
            modes_results[i].append(current_freqs[i])
            
    elapsed_total = time.time() - start_total
    print(f"\nTotal scanning completed in {elapsed_total/60:.2f} minutes.")

    # ==========================================
    # 【绘图 1: 线性坐标图】
    # ==========================================
    plt.figure(figsize=(10, 7))
    colors = ['b', 'r', 'g', 'm']
    labels = ['1st Mode', '2nd Mode', '3rd Mode', '4th Mode']
    
    slope_data = {} # 存储用于拟合的数据

    for i in range(target_modes):
        y_data = modes_results[i]
        valid_pairs = [(b, f) for b, f in zip(valid_betas, y_data) if not np.isnan(f) and b > 0 and f > 0]
        if not valid_pairs:
            continue
            
        b_plot, f_plot = zip(*valid_pairs)
        plt.plot(b_plot, f_plot, '-', color=colors[i], linewidth=2, label=labels[i], alpha=0.8)
        
        # 保存数据用于后续斜率计算
        slope_data[i] = (np.array(b_plot), np.array(f_plot))
        
        # 标注深海工况点
        if any(abs(b - 18350) < 100 for b in b_plot):
            # 找到最接近 18350 的点
            idx = np.argmin(np.abs(np.array(b_plot) - 18350))
            bp, fp = b_plot[idx], f_plot[idx]
            plt.plot(bp, fp, 'ko', markersize=6, zorder=5)
            plt.text(bp, fp, f'  ({int(bp)}, {fp:.1f})', fontsize=9, verticalalignment='bottom')

    plt.xlabel(r'Dimensionless Parameter $\beta$', fontsize=14)
    plt.ylabel(r'Natural Frequency $\omega$', fontsize=14)
    plt.title(r'Variation of Natural Frequencies with beta (Linear Scale)', fontsize=15, pad=15)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.legend(loc='upper left', fontsize=12)
    plt.xlim(0, 20000)
    plt.tight_layout()
    plt.show()

    # ==========================================
    # 【绘图 2: Log-Log 坐标图 + 斜率分析】
    # ==========================================
    plt.figure(figsize=(10, 7))
    
    # 绘制参考斜率线 (辅助线)
    b_ref = np.array([100, 100000])
    plt.loglog(b_ref, b_ref**0.5 * 0.5, 'k--', linewidth=1.5, alpha=0.5, label=r'Reference Slope = 0.5 ($\sqrt{\beta}$)')
    #plt.loglog(b_ref, b_ref**1.0 * 0.05, 'k:', linewidth=1.5, alpha=0.5, label=r'Reference Slope = 1.0 ($\beta$)')

    fitted_slopes = []

    for i in range(target_modes):
        if i not in slope_data:
            continue
        b_arr, f_arr = slope_data[i]
        
        # 只取大 beta 区域进行拟合 (beta > 5000)
        mask = b_arr > 5000
        if np.sum(mask) < 3:
            continue
            
        b_fit = b_arr[mask]
        f_fit = f_arr[mask]
        
        # 线性拟合 log(y) = k * log(x) + c
        log_b = np.log10(b_fit)
        log_f = np.log10(f_fit)
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_b, log_f)
        fitted_slopes.append(slope)
        
        # 绘图
        plt.loglog(b_arr, f_arr, '-', color=colors[i], linewidth=2.5, label=f'{labels[i]} (Slope approx {slope:.2f})', marker='o', markersize=4, alpha=0.8)
        
        # 在图上标注斜率值
        mid_idx = len(b_fit) // 2
        plt.text(b_fit[mid_idx], f_fit[mid_idx]*1.05, f'$k={slope:.2f}$', color=colors[i], fontsize=10, ha='center', bbox=dict(facecolor='white', alpha=0.7))

    plt.xlabel(r'Dimensionless Parameter $\beta$ (Log Scale)', fontsize=14)
    plt.ylabel(r'Natural Frequency $\omega$ (Log Scale)', fontsize=14)
    plt.title(r'Scaling Law Analysis: $\omega \propto \beta^k$ (Log-Log Plot)', fontsize=15, pad=15)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.legend(loc='upper left', fontsize=11)
    plt.tight_layout()
    plt.show()

    # ==========================================
    # 【控制台输出分析结果】
    # ==========================================
    print("\n--- Scaling Law Analysis Results (for β > 5000) ---")
    for i, slope in enumerate(fitted_slopes):
        mode_name = ["1st", "2nd", "3rd", "4th"][i]
        relation = ""
        if 0.45 <= slope <= 0.55:
            relation = "Square Root (∝ √β)"
        elif 0.9 <= slope <= 1.1:
            relation = "Linear (∝ β)"
        else:
            relation = f"Power Law (∝ β^{slope:.2f})"
        
        print(f"Mode {mode_name}: Slope k = {slope:.4f} -> Relation: {relation}")

    print("\n--- Key Results for Paper (β ≈ 18350) ---")
    if 18350 in valid_betas:
        idx = valid_betas.index(18350)
    else:
        idx = np.argmin(np.abs(np.array(valid_betas) - 18350))
    
    print(f"Closest Beta in dataset: {valid_betas[idx]:.1f}")
    for i in range(target_modes):
        val = modes_results[i][idx]
        if not np.isnan(val):
            print(f"  Mode {i+1}: ω = {val:.4f}")