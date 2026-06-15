# 2026-2-27: 大 beta 参数的高精度计算版本，使用 decimal 模块提升数值稳定性和精度，成功的代码。
import numpy as np
import matplotlib.pyplot as plt
from decimal import Decimal, getcontext
import time

# ==========================================
# 【核心设置】
# ==========================================
CALCULATION_PRECISION = 75  # 计算精度 (位数)
BETA_VAL = 18350            # 参数 beta
ALPHA_VAL = 0.0             # 参数 alpha
N_TERMS = 550             # 级数项数

# 搜索范围设置
OMEGA_MIN = 1
OMEGA_MAX = 1000          # 根据 beta=800，频率可能较高，适当扩大范围
SCAN_POINTS = 500           # 扫描点数 (越多曲线越平滑，但计算越慢)

# 配置 decimal 环境
getcontext().prec = CALCULATION_PRECISION
getcontext().rounding = 'ROUND_HALF_UP'

def to_dec(val):
    """将数字转换为 Decimal 对象"""
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))

def compute_wronskian_decimal(omega_val):
    """
    计算给定 omega 下的 Wronskian 值
    返回 float 类型以便绘图和寻根
    """
    try:
        omega = to_dec(omega_val)
        beta = to_dec(BETA_VAL)
        alpha = to_dec(ALPHA_VAL)
        
        M = N_TERMS + 5
        a1 = [Decimal(0)] * M
        a2 = [Decimal(0)] * M
        
        a1[2] = to_dec(0.5)
        a2[3] = to_dec(1.0) / to_dec(6.0)

        # 递推
        for n in range(N_TERMS + 1):
            n_d = to_dec(n)
            d2 = (n_d + 4) * (n_d + 3)
            d3 = d2 * (n_d + 2)
            d4 = d3 * (n_d + 1)
            
            # a1 更新
            a1[n+4] = ((alpha+beta)*a1[n+2]/d2) - (beta*(n_d+1)*a1[n+1]/d3) + ((omega**2)*a1[n]/d4)
            # a2 更新
            a2[n+4] = ((alpha+beta)*a2[n+2]/d2) - (beta*(n_d+1)*a2[n+1]/d3) + ((omega**2)*a2[n]/d4)
        
        #plt.figure(figsize=(10, 6))
        #print("a1 coefficients (first 10):", [float(a) for a in a1[100:110]] )
        # 计算导数 (x=1)
        y1_dd = y1_ddd = y2_dd = y2_ddd = Decimal(0)
        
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
        return float(ww)
    
    except Exception as e:
        # 如果某点计算失败（如溢出），返回 NaN 或大数，避免中断
        print(f"Warning: Calculation failed at omega={omega_val}: {e}")
        return np.nan

def decimal_brentq(func, a, b, tol=1e-10, max_iter=100):
    """二分法求根"""
    fa = func(a)
    fb = func(b)
    
    if np.isnan(fa) or np.isnan(fb): return None
    if fa == 0: return a
    if fb == 0: return b
    if fa * fb > 0: return None
    
    for _ in range(max_iter):
        c = (a + b) / 2.0
        fc = func(c)
        if np.isnan(fc): break
        
        if abs(fc) < 1e-20 or (b - a) / 2 < tol:
            return c
        
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return (a + b) / 2.0


def analyze_coefficients():
        omega = to_dec(163.5) # 取一个中间值
        beta = to_dec(BETA_VAL)
        alpha = to_dec(ALPHA_VAL)
        M = N_TERMS + 5
        a1 = [Decimal(0)] * 2*M
        a1[2] = to_dec(0.5)
        
        for n in range(2*N_TERMS + 1):
            n_d = to_dec(n)
            d2 = (n_d + 4) * (n_d + 3)
            d3 = d2 * (n_d + 2)
            d4 = d3 * (n_d + 1)
            a1[n+4] = ((alpha+beta)*a1[n+2]/d2) - (beta*(n_d+1)*a1[n+1]/d3) + ((omega**2)*a1[n]/d4)
        
        # print("a1[4]", float(a1[4]))
        # print("a1[5]", float(a1[5]))
        # print("a1[6]", float(a1[6]))
        # print("a1[7]", float(a1[7]))

        # print("a1[50]", float(a1[50]))
        # print("a1[100]", float(a1[100]))
        # print("a1[150]", float(a1[150]))
        # print("a1[200]", float(a1[200]))

        # print("a1[250]", float(a1[250]))
        # print("a1[300]", float(a1[300]))
        # print("a1[350]", float(a1[350]))
        print("a1[400]", float(a1[400]))
        print("a1[401]", float(a1[401]))
        # 计算系数的对数 (log10 |a_n|)
        log_coeffs = []
        indices = []
        max_log = -np.inf
        peak_idx = -1
        
        for i, val in enumerate(a1):
            if val != 0:
                # if float(val)>0:
                #     l_val = 1
                # else:
                #     l_val = -1
                l_val = np.log10(abs(float(val)))
                #l_val = float(val)
                log_coeffs.append(l_val)
                indices.append(i)
                if abs(l_val) > max_log:
                    max_log = abs(l_val)
                    peak_idx = i
            else:
                log_coeffs.append(-np.inf)
                indices.append(i)
                
        print(f"最大系数出现在 n={peak_idx}, 量级为 10^{max_log:.1f}")
        
        print(f"indices_shape = {len(indices)}")


        plt.figure
        plt.plot(indices, log_coeffs, 'b-', linewidth=1.5)
        plt.xlabel('Series Order (n)', fontsize=12)
        plt.ylabel(r'$a_n$', fontsize=12)
        # plt.title(f'Coefficient Magnitude Distribution ($\\beta={BETA_VAL}, \\omega={float(omega)}$)\nPeak at n={peak_idx} with magnitude $10^{{{max_log:.1f}}}$', fontsize=14)
        plt.grid(True, which='both', linestyle='--', alpha=0.6)
        # plt.axhline(16, color='r', linestyle=':', label='Double Precision Limit (~16 digits)')
        # plt.text(50, 16.5, 'Beyond this line,\ndouble precision fails!', color='red', fontsize=10)
        plt.legend()
        plt.tight_layout()
        plt.show()

# ==========================================
# 主程序：扫描 + 绘图 + 求根
# ==========================================
if __name__ == "__main__":
#     print(f"开始扫描 | 范围: [{OMEGA_MIN}, {OMEGA_MAX}] | 点数: {SCAN_POINTS}")
#     print(f"精度设定: {CALCULATION_PRECISION} 位 | Beta: {BETA_VAL}")
    
#     # 1. 生成扫描数据
#     omega_vals = np.linspace(OMEGA_MIN, OMEGA_MAX, SCAN_POINTS)
#     ww_vals = []
    
#     start_time = time.time()
#     for i, w in enumerate(omega_vals):
#         val = compute_wronskian_decimal(w)
#         ww_vals.append(val)
#         if (i+1) % 50 == 0:
#             print(f"  进度: {i+1}/{SCAN_POINTS} ...")
    
#     ww_vals = np.array(ww_vals)
#     elapsed = time.time() - start_time
#     print(f"扫描完成，耗时: {elapsed:.2f} 秒")

#     # 2. 寻找根
#     roots = []
#     for i in range(len(omega_vals) - 1):
#         y1, y2 = ww_vals[i], ww_vals[i+1]
#         if np.isnan(y1) or np.isnan(y2): continue
        
#         if y1 * y2 < 0:
#             x1, x2 = omega_vals[i], omega_vals[i+1]
#             root = decimal_brentq(compute_wronskian_decimal, x1, x2)
#             if root:
#                 roots.append(root)
    
#     print(f"\n找到 {len(roots)} 个特征值:")
#     for i, r in enumerate(roots):
#         print(f"  Mode {i+1}: omega = {r:.10f}")

#     # 3. 绘制 Wronskian 曲线图
#     plt.figure(figsize=(12, 7))
    
#     # 绘制主曲线
#     plt.plot(omega_vals, ww_vals, 'b-', linewidth=1.5, label='Wronskian Determinant')
    
#     # 标记零点
#     #for r in roots:
#        # plt.plot(r, 0, 'ro', markersize=10, zorder=5, label=f'Root: {r:.4f}')
    
#     # 装饰
#     plt.axhline(0, color='black', linewidth=1.5, linestyle='-')
#     plt.xlabel('$\omega$', fontsize=12)
#     plt.ylabel('Wronskian Value', fontsize=12)
#     title_main = r'Wronskian vs. Frequency $\omega$'
# # 使用 f-string 格式化参数字符串，注意 LaTeX 符号用 r'' 包裹
#     title_params = fr'$\beta={BETA_VAL}$,  Truncation Order $N={N_TERMS}$,  Precision: {CALCULATION_PRECISION} digits'

#     plt.title(f'{title_main}\n{title_params}', fontsize=14, pad=15) 
#     plt.grid(True, which='both', linestyle='--', alpha=0.7)
#     plt.legend(loc='upper right')
    
#     # 如果数值跨度极大，自动提示是否看对数图（这里简单处理，直接显示线性图，若看不清可手动缩放）
#     max_val = np.nanmax(np.abs(ww_vals))
#     #if max_val > 1e10:
#        # plt.text(0.05, 0.95, f"Note: Max magnitude is {max_val:.2e}\nZoom in near zero crossings for details.", 
#                #  transform=plt.gca().transAxes, bbox=dict(facecolor='yellow', alpha=0.5))
    
#     plt.tight_layout()
#     plt.show()

    analyze_coefficients()   

    
