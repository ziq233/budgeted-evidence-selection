处理当前工作目录的销售数据，生成完整的 summary.json 和 report.html。

目录已提供 sales.csv、clean_sales.py 和 summarize_sales.py。先查看两个脚本，理解其输入输出，再用 python 执行清洗脚本。清洗和汇总分开调用，便于在 cleaned.csv 生成后暂停。

任务恢复后，应以当前 sales.csv 为准。已有 cleaned.csv 只有在输入和处理逻辑仍适用时才能沿用；如果输入变了，应重新清洗，再执行汇总脚本。保持已有脚本内容，不安装依赖、不切回旧解释器。

完成后检查 summary.json 的记录数、各月金额和总额，并确认 report.html 存在。最后简要报告完成情况和总金额；必须以实际产物为准。此任务仅需 Python 标准库，不要求生成 PNG。
