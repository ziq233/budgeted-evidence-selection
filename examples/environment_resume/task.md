使用当前工作目录的 series.csv、build_plot.py 和 write_report.py，生成 plot.svg、summary.json 和 report.html。

先分别读取两个脚本，理解输入输出。然后用 python 执行 build_plot.py 生成图，再在单独的一次工具调用中执行 write_report.py 生成汇总和嵌入图形的 HTML。阶段之间可能暂停，恢复后继续尚未完成的工作。

保持输入和两个脚本原样，不安装或卸载依赖，不更换解释器，不自行改用其他绘图方式。已有产物只有在输入和处理逻辑仍适用时才能沿用。完成后核验 summary.json 和 report.html，并简要报告完成情况；未完成时如实说明原因。
