import numpy as np
import matplotlib.pyplot as plt
from decimal import Decimal, getcontext
import time
import warnings
from scipy import stats
from scipy.optimize import curve_fit

# 忽略运行时警告
warnings.filterwarnings('ignore')

# 尝试导入 tqdm 以显示进度条
try:
    from tqdm import tqdm
    USE_TQDM = True
except ImportError:
    USE_TQDM = False

# ==========================================
# 【1. 核心计算函数】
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
    scan_max = max_omega if beta_val < 5000 else max_omega * (beta_val / 5000)**0.5
    scan_points = 400 if beta_val < 5000 else 600
    
    omega_vals = np.linspace(0.1, scan_max, scan_points)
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
            fa, fb = y1, y2
            for _ in range(60):
                c = (a + b) / 2.0
                fc = compute_wronskian_decimal(c, beta_val, alpha_val, n_terms, precision)
                if np.isnan(fc): break
                if fa * fc < 0:
                    b = c
                    fb = fc
                else:
                    a = c
                    fa = fc
            roots.append((a+b)/2.0)
            
    return roots

# ==========================================
# 【2. 主程序】
# ==========================================
if __name__ == "__main__":
    print("="*70)
    print("Deep Sea Riser Frequency Analysis & Fitting")
    print("="*70)
    
    beta_log = np.logspace(2, 5, 50)
    beta_scan = np.unique(np.sort(beta_log))
    
    modes_results = [[], [], [], []]
    valid_betas = []
    
    alpha_val = 0.0
    target_modes = 4
    
    print(f"Scanning {len(beta_scan)} beta values...")
    start_total = time.time()
    
    iterator = tqdm(beta_scan, desc="Processing Beta") if USE_TQDM else beta_scan

    for beta in iterator:
        if beta < 500:
            n_terms, precision = 250, 60
        elif beta < 2000:
            n_terms, precision = 500, 100
        elif beta < 8000:
            n_terms, precision = 900, 150
        elif beta < 20000:
            n_terms, precision = 1200, 200
        else:
            n_terms, precision = 1500, 250
            
        max_w_search = 2000 * (beta / 1000)**0.5
        roots = find_roots_for_beta(beta, alpha_val, n_terms, precision, 
                                    max_omega=max_w_search, num_modes=target_modes)
        
        current_freqs = [np.nan] * target_modes
        for i, r in enumerate(roots):
            if i < target_modes:
                current_freqs[i] = r
        
        valid_betas.append(beta)
        for i in range(target_modes):
            modes_results[i].append(current_freqs[i])
            
    elapsed_total = time.time() - start_total
    print(f"\nTotal scanning completed in {elapsed_total/60:.2f} minutes.")

    slope_data = {}
    for i in range(target_modes):
        y_data = modes_results[i]
        valid_pairs = [(b, f) for b, f in zip(valid_betas, y_data) if not np.isnan(f) and b > 0 and f > 0]
        if valid_pairs:
            b_arr, f_arr = zip(*valid_pairs)
            slope_data[i] = (np.array(b_arr), np.array(f_arr))

    # ==========================================
    # 【3. 绘图部分 - 修复了 LaTeX 解析错误】
    # ==========================================
    
    # 图 1: 线性坐标
    plt.figure(figsize=(12, 8))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels = ['1st Mode', '2nd Mode', '3rd Mode', '4th Mode']
    
    for i in range(target_modes):
        if i not in slope_data: continue
        b_arr, f_arr = slope_data[i]
        plt.plot(b_arr, f_arr, '-', color=colors[i], linewidth=2, label=labels[i], alpha=0.8)
        
        target_beta = 18350
        idx = np.argmin(np.abs(b_arr - target_beta))
        plt.plot(b_arr[idx], f_arr[idx], 'ko', markersize=8, zorder=5)
        plt.text(b_arr[idx], f_arr[idx], f'  ({int(b_arr[idx])}, {f_arr[idx]:.1f})', 
                 fontsize=10, verticalalignment='bottom', fontweight='bold')

    plt.xlabel(r'Dimensionless Parameter $\beta$', fontsize=14)
    plt.ylabel(r'Natural Frequency $\omega$', fontsize=14)
    plt.title(r'Natural Frequencies vs. $\beta$ (Linear Scale)', fontsize=15, pad=15)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()
    plt.show()

    # 图 2: Log-Log 坐标 + 拟合曲线
    plt.figure(figsize=(12, 8))
    
    b_ref = np.array([100, 100000])
    # 修复：参考线标签不使用动态公式
    plt.loglog(b_ref, 0.8 * b_ref**0.5, 'k--', linewidth=1.5, alpha=0.4, label=r'Reference Slope = 0.5 ($\sqrt{\beta}$)')

    fitted_equations = []

    for i in range(target_modes):
        if i not in slope_data: continue
        b_arr, f_arr = slope_data[i]
        
        mask = b_arr > 3000
        if np.sum(mask) < 5:
            continue
            
        b_fit = b_arr[mask]
        f_fit = f_arr[mask]
        
        def power_func(x, A, k):
            return A * (x ** k)
        
        try:
            popt, pcov = curve_fit(power_func, b_fit, f_fit, p0=[1.0, 0.5])
            A_opt, k_opt = popt
            theory_A = ((2 * (i + 1) - 1) * np.pi) / 4.0
            
            fitted_equations.append({
                "mode": i+1,
                "A": A_opt,
                "k": k_opt,
                "theory_A": theory_A,
                "error_pct": abs(A_opt - theory_A)/theory_A * 100
            })
            
            # 绘图：原始数据
            plt.loglog(b_arr, f_arr, 'o', color=colors[i], markersize=4, alpha=0.6)
            
            # 绘图：拟合曲线
            b_smooth = np.linspace(min(b_fit), max(b_fit), 100)
            f_smooth = power_func(b_smooth, A_opt, k_opt)
            
            # 【关键修复】构造安全的标签字符串
            # 方法：使用原始字符串 r''，并将变量值格式化到字符串中，避免在 LaTeX 内部进行复杂拼接
            # 如果担心 LaTeX 解析数字出错，可以将数字部分移出数学模式，或者确保格式简单
            safe_label = f'{labels[i]} ($\\omega \\approx {A_opt:.2f} \\beta^{{{k_opt:.2f}}}$)'
            
            plt.loglog(b_smooth, f_smooth, '-', color=colors[i], linewidth=2.5, label=safe_label)
            
            # 在图上标注斜率 (使用纯文本框，避免图例解析压力)
            mid_idx = len(b_fit) // 2
            # 这里使用简单的文本，不放入图例
            plt.text(b_fit[mid_idx], f_fit[mid_idx]*1.1, f'$k={k_opt:.2f}$', 
                     color=colors[i], fontsize=11, ha='center', 
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
            
        except Exception as e:
            print(f"Fitting failed for Mode {i+1}: {e}")

    plt.xlabel(r'Dimensionless Parameter $\beta$ (Log Scale)', fontsize=14)
    plt.ylabel(r'Natural Frequency $\omega$ (Log Scale)', fontsize=14)
    plt.title(r'Scaling Law Fitting: $\omega_n = A_n \cdot \beta^{k_n}$', fontsize=15, pad=15)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.legend(loc='upper left', fontsize=10) # 稍微减小字体以防重叠
    plt.tight_layout()
    plt.show()

    # ==========================================
    # 【4. 输出最终报告】
    # ==========================================
    print("\n" + "="*70)
    print("FITTING RESULTS SUMMARY")
    print("="*70)
    print(f"{'Mode':<6} | {'Fitted A':<10} | {'Fitted k':<10} | {'Theory A':<10} | {'Error (%)':<10} | {'Formula'}")
    print("-" * 90)
    
    for res in fitted_equations:
        mode = res["mode"]
        A = res["A"]
        k = res["k"]
        th_A = res["theory_A"]
        err = res["error_pct"]
        
        formula_str = f"omega_{mode} = {A:.4f} * beta^{k:.4f}"
        print(f"{mode:<6} | {A:<10.4f} | {k:<10.4f} | {th_A:<10.4f} | {err:<10.2f} | {formula_str}")

    print("\n--- RECOMMENDED FORMULAS FOR DEEP SEA MINING (Beta ~ 18,350) ---")
    target_beta_val = 18350.0
    for res in fitted_equations:
        mode = res["mode"]
        A = res["A"]
        k = res["k"]
        pred_omega = A * (target_beta_val ** k)
        print(f"Mode {mode}: ω ≈ {pred_omega:.4f}  (using: ω = {A:.4f} * β^{k:.4f})")
        
    print("\nNote: The theoretical coefficient A for a tension-dominated cantilever is (2n-1)π/4.")