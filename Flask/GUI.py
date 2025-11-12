import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import io
import utils
from model import model, transform, num_classes  # 从 model.py 引入模型
import torch, re


# ------------------ GUI 主类 ------------------ #
class PlantDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Leaf Recognition - Plant Disease Detection")
        self.root.geometry("900x1200")
        self.root.resizable(False, False)

        # 左侧区域 300×1200
        self.left_frame = tk.Frame(self.root, width=300, height=1200, bg="#e8f5e9")
        self.left_frame.pack(side="left", fill="y")
        self.left_frame.pack_propagate(False)

        intro_text = (
            "🌿 Leaf Recognition  \n\n"
            "快速检测植物叶片病害并提供防治建议。\n\n"
            "支持识别 14种植物的38 种植物病害，如：\n"
            "🍅 Tomato, 🍎 Apple, 🌽 Corn, 🍇 Grape 等。\n\n"
            "使用步骤：\n"
            "① 点击右侧按钮上传叶片图片\n"
            "② 程序将自动识别病害类型\n"
            "③ 在下方查看详细描述和防治建议\n\n\n\n\n\n\n\n"
            "               made by 22120711 程锶薇"
            
        )
        tk.Label(
            self.left_frame,
            text=intro_text,
            justify="left",
            wraplength=260,
            bg="#e8f5e9",
            font=("Segoe UI", 10),
        ).pack(padx=20, pady=20, anchor="n")

        # 右侧主界面 900×1200 分成 3 行（图片 / 按钮 / 结果）
        self.right_frame = tk.Frame(self.root, width=1200, height=1200, bg="#ffffff")
        self.right_frame.pack(side="right", fill="both", expand=False)
        self.right_frame.pack_propagate(False)
        self.right_frame.grid_rowconfigure(0, minsize=350)
        self.right_frame.grid_rowconfigure(1, minsize=60)
        self.right_frame.grid_rowconfigure(2, minsize=190)
        self.right_frame.grid_columnconfigure(0, weight=1)

        # 图片展示区
        self.image_container = tk.Frame(self.right_frame, bg="#f0f0f0", relief="ridge")
        self.image_container.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 5))
        self.image_container.grid_propagate(False)

        self.image_label = tk.Label(self.image_container, bg="#f0f0f0")
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")

        self.IMAGE_MAX_W, self.IMAGE_MAX_H = 880, 340

        # 上传按钮
        btn_frame = tk.Frame(self.right_frame, bg="#ffffff")
        btn_frame.grid(row=1, column=0, sticky="n", pady=(5, 5))
        tk.Button(
            btn_frame,
            text="上传图片并预测",
            command=self.upload_and_predict,
            bg="#1976D2",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            width=18,
        ).pack(pady=6)

        # 结果显示区
        result_frame = tk.Frame(self.right_frame, bg="#ffffff")
        result_frame.grid(row=2, column=0, sticky="nsew", padx=10, pady=(5, 10))
        result_frame.grid_propagate(False)

        self.result_scrollbar = ttk.Scrollbar(result_frame, orient="vertical")
        self.result_scrollbar.pack(side="right", fill="y")

        self.result_text = tk.Text(
            result_frame,
            wrap="word",
            yscrollcommand=self.result_scrollbar.set,
            bg="#fafafa",
            fg="#111",
            font=("Segoe UI", 10),
        )
        self.result_text.pack(side="left", fill="both", expand=True)
        self.result_scrollbar.config(command=self.result_text.yview)
        self.result_text.insert("1.0", "预测结果将在这里显示...\n")
        self.result_text.config(state="disabled")

        self.photo = None
        self.current_image_path = None

    # 上传图片并预测
    def upload_and_predict(self):
        file_path = filedialog.askopenfilename(
            title="选择叶片图片",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")],
        )
        if not file_path:
            return

        try:
            img = Image.open(file_path).convert("RGB")
        except Exception as e:
            messagebox.showerror("读取图片失败", f"无法打开图片文件：{e}")
            return

        img_copy = img.copy()
        img_copy.thumbnail((self.IMAGE_MAX_W, self.IMAGE_MAX_H), Image.ANTIALIAS)
        self.photo = ImageTk.PhotoImage(img_copy)
        self.image_label.configure(image=self.photo)

        # 预测
        prediction = self.predict_image(file_path)
        self.show_result(prediction)

    # 模型预测逻辑
    def predict_image(self, file_path):
        try:
            img = Image.open(file_path).convert("RGB")
            tensor = transform(img)
            xb = tensor.unsqueeze(0)
            with torch.no_grad():
                yb = model(xb)
                _, preds = torch.max(yb, dim=1)
            pred_label = num_classes[preds[0].item()]
            return pred_label
        except Exception as e:
            messagebox.showerror("预测错误", f"模型运行出错：{e}")
            return "预测失败"

    def show_result(self, result_key):
        desc_html = utils.disease_dic.get(result_key, "未找到该类别的描述。")
        desc_txt = (
            desc_html
            .replace("<br/>", "\n")
            .replace("<b>", "")
            .replace("</b>", "")
            .replace("<br>", "\n")
        )
        result = f"🩺 预测结果: {result_key}\n{desc_txt}\n\n\n\n"

        self.result_text.config(state="normal")
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, result)
        self.result_text.see("1.0")
        self.result_text.config(state="disabled")  

# ------------------ 程序入口 ------------------ #
if __name__ == "__main__":
    root = tk.Tk()
    app = PlantDiseaseApp(root)
    root.mainloop()
