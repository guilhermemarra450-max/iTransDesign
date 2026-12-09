from pathlib import Path
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from scipy import stats

# 尝试导入seaborn以获取丰富的调色板（若未安装则回退）
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("Seaborn未安装，将使用matplotlib默认颜色循环。")

# ======================== 全局字体设置（解决中文显示） ========================
font_names = {font.name for font in font_manager.fontManager.ttflist}
plot_font = next(name for name in ('Arial', 'Liberation Sans', 'DejaVu Sans') if name in font_names)
plt.rcParams['font.family'] = [plot_font]
plt.rcParams['font.sans-serif'] = [plot_font]
plt.rcParams['axes.unicode_minus'] = False   # 正常显示负号

# ======================== 语言字典 ========================
TEXTS = {
    'zh': {
        'window_title': '残差分析工具 - 残差分布图与散点图',
        'open_csv': '打开CSV文件',
        'save_fig': '保存当前图表',
        'hist_bins': '直方图分组数 (bins):',
        'show_kde': '显示核密度估计曲线 (KDE)',
        'show_normal': '显示理论正态曲线',
        'stats_title': '残差统计信息',
        'lang_switch': 'English / 中文',
        'color_scheme': '配色方案',
        'sample_size': '样本量',
        'mean': '均值',
        'std': '标准差',
        'skewness': '偏度',
        'kurtosis': '峰度',
        'min': '最小值',
        'max': '最大值',
        'shapiro_title': 'Shapiro-Wilk p值',
        'normality_conclusion_accept': '结论: 不能拒绝正态性假设 (p>0.05)',
        'normality_conclusion_reject': '结论: 拒绝正态性假设 (p<0.05)',
        'normality_failed': '正态检验失败 (样本量过大或scipy错误)',
        'hist_title': '残差分布图 (密度直方图)',
        'scatter_title': '残差 vs 预测值 散点图',
        'xlabel_residual': '残差',
        'ylabel_density': '密度',
        'xlabel_predicted': '预测值',
        'ylabel_residual': '残差',
        'hist_label': '残差直方图',
        'kde_label': 'KDE 密度曲线',
        'normal_label': '理论正态分布',
        'zero_line': 'y=0 参考线',
        'info_tip': '提示：可使用matplotlib工具栏缩放/平移',
        'load_success': '成功加载数据，共 {} 个样本',
        'load_error_cols': 'CSV文件必须包含 \'predicted_values\' 和 \'residuals\' 列',
        'load_error_empty': 'CSV文件无有效数据',
        'load_file_error': '无法读取文件：\n{}',
        'save_success': '图片已保存至：{}',
    },
    'en': {
        'window_title': 'Residual Analysis Tool - Residual Distribution & Scatter',
        'open_csv': 'Open CSV File',
        'save_fig': 'Save Figure',
        'hist_bins': 'Histogram bins:',
        'show_kde': 'Show KDE Curve',
        'show_normal': 'Show Theoretical Normal Curve',
        'stats_title': 'Residual Statistics',
        'lang_switch': 'English / 中文',
        'color_scheme': 'Color Scheme',
        'sample_size': 'Sample size',
        'mean': 'Mean',
        'std': 'Std. deviation',
        'skewness': 'Skewness',
        'kurtosis': 'Kurtosis',
        'min': 'Minimum',
        'max': 'Maximum',
        'shapiro_title': 'Shapiro-Wilk p-value',
        'normality_conclusion_accept': 'Conclusion: Cannot reject normality (p>0.05)',
        'normality_conclusion_reject': 'Conclusion: Reject normality (p<0.05)',
        'normality_failed': 'Normality test failed (large sample or scipy error)',
        'hist_title': 'Residual Distribution (Density Histogram)',
        'scatter_title': 'Residuals vs Predicted Values',
        'xlabel_residual': 'Residual',
        'ylabel_density': 'Density',
        'xlabel_predicted': 'Predicted value',
        'ylabel_residual': 'Residual',
        'hist_label': 'Residual histogram',
        'kde_label': 'KDE density',
        'normal_label': 'Theoretical normal',
        'zero_line': 'y=0 reference',
        'info_tip': 'Tip: Use matplotlib toolbar to zoom/pan',
        'load_success': 'Successfully loaded {} samples',
        'load_error_cols': 'CSV must contain \'predicted_values\' and \'residuals\' columns',
        'load_error_empty': 'No valid data in CSV',
        'load_file_error': 'Failed to read file:\n{}',
        'save_success': 'Figure saved to: {}',
    }
}

# 可用的配色方案（根据提供的txt）
COLOR_SCHEMES = [
    'deep', 'muted', 'bright', 'pastel', 'dark', 'colorblind',
    'Set1', 'Set2', 'tab10',
    'viridis', 'plasma', 'coolwarm', 'RdBu_r', 'RdYlBu', 'seismic'
]

def get_main_color(scheme):
    """根据配色方案名称返回一个主色（用于直方图和散点图）"""
    if HAS_SEABORN:
        try:
            if scheme in ['deep', 'muted', 'bright', 'pastel', 'dark', 'colorblind',
                          'Set1', 'Set2', 'tab10']:
                palette = sns.color_palette(scheme)
                return palette[0]  # 返回第一个颜色
            else:
                # 对于colormap，取中间位置的颜色
                cmap = plt.get_cmap(scheme)
                return cmap(0.5)
        except Exception:
            pass
    # 回退：使用matplotlib内置tab10或colormap
    if scheme in ['Set1', 'Set2', 'tab10']:
        cmap = plt.get_cmap('tab10')
        return cmap(0)
    elif scheme in ['viridis', 'plasma', 'coolwarm', 'RdBu_r', 'RdYlBu', 'seismic']:
        cmap = plt.get_cmap(scheme)
        return cmap(0.5)
    else:
        # 默认蓝色
        return 'steelblue'

class ResidualAnalyzer:
    def __init__(self, root):
        self.root = root
        self.lang = 'en'   # 当前语言
        self.current_color_scheme = tk.StringVar(value='viridis')
        self.bins = tk.IntVar(value=30)
        self.show_kde = tk.BooleanVar(value=True)
        self.show_normal = tk.BooleanVar(value=False)

        self.df = None
        self.create_widgets()
        self.update_all_texts()
        self.load_csv_file(Path(__file__).resolve().with_name("pre-residual_data.csv"))

    def load_csv_file(self, file_path=None):
        manual = file_path is None
        if manual:
            file_path = filedialog.askopenfilename(
                title=self.text('open_csv'),
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
        if not file_path:
            return
        try:
            df_new = pd.read_csv(file_path)
            if 'predicted_values' not in df_new.columns or 'residuals' not in df_new.columns:
                messagebox.showerror(self.text('load_error_cols'), self.text('load_error_cols'))
                return
            df_new = df_new[['predicted_values', 'residuals']].apply(pd.to_numeric, errors='raise')
            if not np.isfinite(df_new.to_numpy()).all():
                raise ValueError("The CSV contains missing or non-finite values.")
            if len(df_new) == 0:
                messagebox.showerror(self.text('load_error_empty'), self.text('load_error_empty'))
                return
            self.df = df_new
            self.update_plots()
            if manual:
                messagebox.showinfo("Success", self.text('load_success').format(len(self.df)))
        except Exception as e:
            messagebox.showerror("Error", self.text('load_file_error').format(str(e)))

    def save_figure(self):
        if self.df is None or self.df.empty:
            messagebox.showwarning('No data', self.text('load_error_empty'))
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG图片", "*.png"), ("JPEG图片", "*.jpg"), ("PDF文件", "*.pdf")]
        )
        if file_path:
            self.fig.savefig(file_path, dpi=150, bbox_inches='tight')
            messagebox.showinfo("Success", self.text('save_success').format(file_path))

    def text(self, key):
        """根据当前语言返回对应的字符串"""
        return TEXTS[self.lang].get(key, key)

    def toggle_language(self):
        """切换中英文并刷新界面"""
        self.lang = 'en' if self.lang == 'zh' else 'zh'
        self.update_all_texts()
        self.update_plots()   # 图表标题和轴标签也会更新

    def update_all_texts(self):
        """更新所有控件的文本（包括按钮、标签、框架标题）"""
        # 窗口标题
        self.root.title(self.text('window_title'))
        # 按钮
        self.btn_open.config(text=self.text('open_csv'))
        self.btn_save.config(text=self.text('save_fig'))
        # 标签
        self.label_bins.config(text=self.text('hist_bins'))
        self.cb_kde.config(text=self.text('show_kde'))
        self.cb_normal.config(text=self.text('show_normal'))
        self.stats_frame.config(text=self.text('stats_title'))
        self.lang_btn.config(text=self.text('lang_switch'))
        self.color_label.config(text=self.text('color_scheme'))
        self.info_label.config(text=self.text('info_tip'))
        # 刷新统计信息（里面的文字也会变成英文）
        self.update_stats()

    def create_widgets(self):
        # 主框架
        control_frame = tk.Frame(self.root, width=260, bg='#f0f0f0')
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        plot_frame = tk.Frame(self.root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # --- 文件操作 ---
        self.btn_open = tk.Button(control_frame, command=self.load_csv_file,
                                  bg='#4CAF50', fg='white', font=('Arial', 10, 'bold'))
        self.btn_open.pack(pady=(10,5), padx=10, fill=tk.X)

        self.btn_save = tk.Button(control_frame, command=self.save_figure,
                                  bg='#2196F3', fg='white', font=('Arial', 10, 'bold'))
        self.btn_save.pack(pady=5, padx=10, fill=tk.X)

        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, pady=10)

        # --- 直方图参数 ---
        self.label_bins = tk.Label(control_frame, bg='#f0f0f0', anchor='w')
        self.label_bins.pack(pady=(10,0), padx=10, fill=tk.X)
        bins_scale = tk.Scale(control_frame, from_=5, to=100, orient=tk.HORIZONTAL,
                              variable=self.bins, resolution=1, command=lambda x: self.update_plots())
        bins_scale.pack(padx=10, fill=tk.X)

        # KDE 和正态曲线复选框
        self.cb_kde = tk.Checkbutton(control_frame, variable=self.show_kde,
                                     command=self.update_plots, bg='#f0f0f0', anchor='w')
        self.cb_kde.pack(pady=(10,0), padx=10, fill=tk.X)

        self.cb_normal = tk.Checkbutton(control_frame, variable=self.show_normal,
                                        command=self.update_plots, bg='#f0f0f0', anchor='w')
        self.cb_normal.pack(pady=(5,0), padx=10, fill=tk.X)

        # --- 配色方案选择 ---
        self.color_label = tk.Label(control_frame, bg='#f0f0f0', anchor='w')
        self.color_label.pack(pady=(10,0), padx=10, fill=tk.X)
        color_combo = ttk.Combobox(control_frame, textvariable=self.current_color_scheme,
                                   values=COLOR_SCHEMES, state='readonly')
        color_combo.pack(pady=(2,5), padx=10, fill=tk.X)
        color_combo.bind('<<ComboboxSelected>>', lambda e: self.update_plots())

        # --- 语言切换按钮 ---
        self.lang_btn = tk.Button(control_frame, command=self.toggle_language,
                                  bg='#FFC107', fg='black', font=('Arial', 9))
        self.lang_btn.pack(pady=(10,5), padx=10, fill=tk.X)

        # --- 统计信息框 ---
        self.stats_frame = tk.LabelFrame(control_frame, bg='#f0f0f0', padx=5, pady=5)
        self.stats_frame.pack(pady=(10,10), padx=10, fill=tk.BOTH, expand=True)
        self.stats_text = tk.Text(self.stats_frame, height=12, width=30, bg='#ffffff', font=('Consolas', 9))
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        scroll = tk.Scrollbar(self.stats_text, command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # 提示信息
        self.info_label = tk.Label(control_frame, bg='#f0f0f0', fg='gray', font=('Arial', 8))
        self.info_label.pack(side=tk.BOTTOM, pady=10)

        # --- 绘图区域 ---
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_stats(self):
        """更新统计信息（中英文由当前语言决定）"""
        if self.df is None or self.df.empty:
            return
        residuals = self.df['residuals']
        n = len(residuals)
        mean_r = residuals.mean()
        std_r = residuals.std(ddof=1)
        skewness = residuals.skew()
        kurt = residuals.kurtosis()
        try:
            shapiro_stat, shapiro_p = stats.shapiro(residuals)
            p_text = f"{self.text('shapiro_title')}: {shapiro_p:.4f}\n"
            if shapiro_p > 0.05:
                normality_text = self.text('normality_conclusion_accept')
            else:
                normality_text = self.text('normality_conclusion_reject')
        except Exception:
            p_text = ""
            normality_text = self.text('normality_failed')
        min_r = residuals.min()
        max_r = residuals.max()

        stats_str = f"{self.text('sample_size')}: {n}\n" \
                    f"{self.text('mean')}: {mean_r:.6f}\n" \
                    f"{self.text('std')}: {std_r:.6f}\n" \
                    f"{self.text('skewness')}: {skewness:.4f}\n" \
                    f"{self.text('kurtosis')}: {kurt:.4f}\n" \
                    f"{self.text('min')}: {min_r:.4f}\n" \
                    f"{self.text('max')}: {max_r:.4f}\n\n" \
                    f"{p_text}{normality_text}"

        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, stats_str)

    def update_plots(self):
        if self.df is None or self.df.empty:
            return

        residuals = self.df['residuals']
        predicted = self.df['predicted_values']
        bins = self.bins.get()
        show_kde = self.show_kde.get()
        show_normal = self.show_normal.get()
        color_scheme = self.current_color_scheme.get()
        main_color = get_main_color(color_scheme)

        self.ax1.clear()
        self.ax2.clear()

        # ---------- 子图1：残差分布 ----------
        self.ax1.hist(residuals, bins=bins, density=True, alpha=0.6,
                      color=main_color, edgecolor='black', linewidth=0.5,
                      label=self.text('hist_label'))
        if show_kde:
            try:
                kde = stats.gaussian_kde(residuals)
                x_range = np.linspace(residuals.min(), residuals.max(), 500)
                kde_vals = kde(x_range)
                self.ax1.plot(x_range, kde_vals, 'r-', linewidth=2, label=self.text('kde_label'))
            except Exception:
                pass
        if show_normal:
            mu, std = residuals.mean(), residuals.std(ddof=0)
            x_norm = np.linspace(residuals.min(), residuals.max(), 500)
            norm_pdf = stats.norm.pdf(x_norm, mu, std)
            self.ax1.plot(x_norm, norm_pdf, 'k--', linewidth=2, label=self.text('normal_label'))

        self.ax1.set_xlabel(self.text('xlabel_residual'), fontsize=14)
        self.ax1.set_ylabel(self.text('ylabel_density'), fontsize=14)
        #self.ax1.set_title(self.text('hist_title'), fontsize=9)
        self.ax1.tick_params(axis='both', labelsize=12)
        self.ax1.legend(loc='best', fontsize=10)
        self.ax1.grid(True, linestyle='--', linewidth=0.3, alpha=0.25)

        # ---------- 子图2：残差散点图 ----------
        self.ax2.scatter(predicted, residuals, s=20, alpha=0.7,
                         c=[main_color], edgecolors='k', linewidth=0.3)
        self.ax2.axhline(y=0, color='red', linestyle='--', linewidth=1.5, label=self.text('zero_line'))
        self.ax2.set_xlabel(self.text('xlabel_predicted'), fontsize=14)
        self.ax2.set_ylabel(self.text('ylabel_residual'), fontsize=14)
        #self.ax2.set_title(self.text('scatter_title'), fontsize=9)
        self.ax2.tick_params(axis='both', labelsize=12)
        self.ax2.legend(loc='best', fontsize=10)
        self.ax2.grid(True, linestyle='--', linewidth=0.3, alpha=0.25)

        self.fig.tight_layout(pad=3.0)
        self.canvas.draw_idle()

        # 更新统计信息（语言可能已改变）
        self.update_stats()

if __name__ == "__main__":
    root = tk.Tk()
    app = ResidualAnalyzer(root)
    root.mainloop()