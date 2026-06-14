"""基于视觉大模型与量子信息理论的建筑风格智能识别系统 - Streamlit Web 应用。

提供统一展示面板：
    1. 建筑风格预测（Zero-shot / LoRA）
    2. Grad-CAM 热力图可视化
    3. 量子分析结果（熵、纯度、谱分解）
    4. 可选：SAM / Grounding DINO 图像分割预处理

Usage:
    streamlit run app.py
"""

import os
import sys

import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib

# matplotlib 中文字体配置
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
matplotlib.rcParams["axes.unicode_minus"] = False

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    STYLE_LABELS,
    STYLE_LABELS_CN,
    OUTPUT_DIR,
    DEVICE,
    IMAGE_DIR,
    CLIP_MODEL_NAME,
    SEGMENTATION_BACKEND,
    CPU_OFFLOAD,
)
from core.clip_extractor import CLIPFeatureExtractor
from core.style_classifier import ZeroShotStyleClassifier
from core.quantum_analysis import analyze_from_embeddings
from core.gradcam import GradCAMGenerator, overlay_gradcam_on_image
from core.model_registry import get_image_size, get_embedding_dim, get_patch_grid

# === 页面配置 ===
st.set_page_config(
    page_title="建筑风格智能识别系统",
    page_icon="🏛️",
    layout="wide",
)


@st.cache_resource
def load_clip_extractor():
    """加载并缓存 CLIP 特征提取器。"""
    return CLIPFeatureExtractor(
        model_name=CLIP_MODEL_NAME,
        device=DEVICE,
        cpu_offload=CPU_OFFLOAD,
    )


@st.cache_resource
def load_style_classifier():
    """加载并缓存零样本风格分类器。"""
    clip = load_clip_extractor()
    return ZeroShotStyleClassifier(clip)


@st.cache_resource
def load_gradcam_generator():
    """加载并缓存 Grad-CAM 生成器。"""
    clip = load_clip_extractor()
    return GradCAMGenerator(
        clip.model, device=DEVICE, model_name=CLIP_MODEL_NAME
    )


def render_quantum_results(result):
    """渲染量子分析结果。

    Args:
        result: QuantumAnalysisResult 数据类实例。
    """
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="冯诺依曼熵 S(ρ)",
            value=f"{result.von_neumann_entropy:.4f}",
            help="S(ρ) = -Tr(ρ·log(ρ))。熵值越高表示特征多样性越强。",
        )

    with col2:
        st.metric(
            label="纯度 Tr(ρ²)",
            value=f"{result.purity:.4f}",
            help="Tr(ρ²)。取值范围 1/d（最大混合态）到 1（纯态）。",
        )

    with col3:
        st.metric(
            label="有效秩 exp(S)",
            value=f"{result.effective_rank:.2f}",
            help="exp(S(ρ))。主导特征分量的有效数量。",
        )

    # 特征值谱图
    st.subheader("特征值谱图")

    fig, ax = plt.subplots(figsize=(10, 4))
    eigenvalues = result.eigenvalues
    n_show = min(50, len(eigenvalues))
    ax.bar(range(n_show), eigenvalues[:n_show], color="steelblue", alpha=0.8)
    ax.set_xlabel("分量索引")
    ax.set_ylabel("特征值 λᵢ")
    ax.set_title("密度矩阵特征值谱")
    ax.set_xlim(-0.5, n_show - 0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # 密度矩阵热图
    st.subheader("密度矩阵 ρ（左上 20×20 子块）")

    rho = result.density_matrix
    block_size = min(20, rho.shape[0])
    rho_block = rho[:block_size, :block_size]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(rho_block, cmap="RdBu_r", aspect="equal")
    ax.set_xlabel("分量 j")
    ax.set_ylabel("分量 i")
    ax.set_title("ρ[i, j]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_style_prediction(prediction):
    """渲染风格预测结果。

    Args:
        prediction: StylePrediction 数据类实例。
    """
    st.subheader("风格预测")

    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="预测风格", value=prediction.label_cn)
    with col2:
        st.metric(label="置信度", value=f"{prediction.confidence:.1%}")

    # 全部风格置信度条形图
    st.subheader("各风格得分")

    sorted_scores = sorted(
        prediction.all_scores.items(), key=lambda x: x[1], reverse=True
    )
    labels = [
        f"{STYLE_LABELS_CN.get(l, l)}\n({l})" for l, _ in sorted_scores
    ]
    scores = [s for _, s in sorted_scores]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(range(len(labels)), scores, color="steelblue", alpha=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("置信度")
    ax.set_title("建筑风格分类得分")
    ax.invert_yaxis()

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.1%}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main():
    """Streamlit 主应用。"""
    st.title("🏛️ 建筑风格智能识别系统")
    st.markdown(
        "**基于视觉大模型与量子信息理论分析**"
    )

    st.divider()

    # === 侧边栏 ===
    with st.sidebar:
        st.header("设置")

        # 模型信息
        emb_dim = get_embedding_dim(CLIP_MODEL_NAME)
        img_size = get_image_size(CLIP_MODEL_NAME)
        st.caption(
            f"CLIP 模型: **{CLIP_MODEL_NAME}** | "
            f"嵌入维度: {emb_dim} | "
            f"输入尺寸: {img_size}px"
        )
        if CPU_OFFLOAD:
            st.caption("CPU 卸载: 已启用")

        st.divider()

        # 分割后端选择
        seg_enabled = st.checkbox("启用图像分割预处理", value=False)
        if seg_enabled:
            seg_backend = st.radio(
                "分割后端",
                options=["SAM（自动分割）", "Grounding DINO（文本提示）"],
                index=0 if SEGMENTATION_BACKEND == "sam" else 1,
            )
            seg_prompt = "building"
            if "Grounding DINO" in seg_backend:
                seg_prompt = st.text_input(
                    "分割提示词",
                    value="building",
                    help="输入要分割的目标物体描述（英文），如 'gothic facade'。",
                )
        else:
            seg_backend = None
            seg_prompt = None

        st.divider()

        analysis_mode = st.radio(
            "分析模式",
            options=["零样本分类 (CLIP)", "LoRA 微调模型"],
            index=0,
            help="选择使用 CLIP 零样本分类还是 LoRA 微调适配模型。",
        )

        lora_weights_path = None
        if analysis_mode == "LoRA 微调模型":
            lora_weights_path = st.text_input(
                "LoRA 权重路径",
                value="./models/lora_clip",
                help="已保存的 LoRA 适配器权重路径。",
            )

        show_gradcam = st.checkbox("显示 Grad-CAM 热力图", value=True)
        show_quantum = st.checkbox("显示量子分析", value=True)

        st.divider()
        st.markdown("### 关于本系统")
        st.markdown(
            "本系统融合 CLIP 零样本分类与量子信息理论，"
            "对建筑图像进行风格识别与可解释性分析。"
        )

    # === 图片上传 ===
    st.header("📤 上传建筑图片")

    uploaded_file = st.file_uploader(
        "选择图片文件",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="上传建筑图片进行风格分析。",
    )

    # 示例图片选择
    sample_images = []
    if os.path.isdir(IMAGE_DIR):
        sample_images = [
            f
            for f in os.listdir(IMAGE_DIR)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

    if sample_images:
        st.markdown("**或选择示例图片：**")
        selected_sample = st.selectbox(
            "示例图片",
            options=["（无）"] + sample_images,
            index=0,
        )
    else:
        selected_sample = "（无）"

    # 确定要处理的图片
    image = None
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
    elif selected_sample != "（无）":
        sample_path = os.path.join(IMAGE_DIR, selected_sample)
        image = Image.open(sample_path).convert("RGB")

    if image is None:
        st.info("👆 请上传图片或选择示例图片开始分析。")
        return

    # 显示图片
    st.divider()
    col_img, col_info = st.columns([1, 1])

    with col_img:
        st.subheader("输入图片")
        st.image(image, use_container_width=True)

    # === 图像分割预处理 ===
    if seg_enabled and seg_backend:
        with st.spinner("正在分割建筑主体..."):
            try:
                from core.segmentation import create_segmentation_backend

                backend_name = (
                    "grounding_dino"
                    if "Grounding DINO" in seg_backend
                    else "sam"
                )
                seg = create_segmentation_backend(backend_name, device=DEVICE)
                image_np = np.array(image)
                mask = seg.segment(
                    image_np,
                    prompt=seg_prompt if backend_name == "grounding_dino" else None,
                )
                result_np = np.ones_like(image_np) * 255
                result_np[mask] = image_np[mask]
                image = Image.fromarray(result_np)
                with col_img:
                    st.image(image, caption="分割结果", use_container_width=True)
            except Exception as e:
                st.warning(f"分割失败：{e}。使用原始图片继续。")

    # === 加载模型 ===
    with st.spinner("正在加载模型..."):
        clip_extractor = load_clip_extractor()
        classifier = load_style_classifier()

    # === 风格分类 ===
    with col_info:
        st.subheader("分类结果")

        with st.spinner("正在分析建筑风格..."):
            prediction = classifier.classify(image)

        render_style_prediction(prediction)

    # === Grad-CAM ===
    if show_gradcam:
        st.divider()
        st.header("🔥 Grad-CAM 可解释性分析")

        with st.spinner("正在生成 Grad-CAM 热力图..."):
            try:
                gradcam_gen = load_gradcam_generator()
                grid_size = get_patch_grid(CLIP_MODEL_NAME)
                heatmap = gradcam_gen.generate(
                    image,
                    preprocess_fn=clip_extractor.preprocess,
                    grid_size=grid_size,
                )
                overlay = overlay_gradcam_on_image(image, heatmap)

                col_orig, col_heat, col_over = st.columns(3)
                with col_orig:
                    st.image(image, caption="原始图片", use_container_width=True)
                with col_heat:
                    st.image(heatmap, caption="Grad-CAM 热力图", use_container_width=True)
                with col_over:
                    st.image(overlay, caption="叠加可视化", use_container_width=True)
            except Exception as e:
                st.warning(f"Grad-CAM 生成失败：{e}")
                st.info("部分模型架构可能不支持此功能。")

    # === 量子分析 ===
    if show_quantum:
        st.divider()
        st.header("⚛️ 量子信息分析")

        with st.spinner("正在计算量子指标..."):
            try:
                import torchvision.transforms as T

                img_size = get_image_size(CLIP_MODEL_NAME)

                augmentations = T.Compose([
                    T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                    T.RandomHorizontalFlip(),
                    T.ColorJitter(brightness=0.2, contrast=0.2),
                ])

                augmented_images = [augmentations(image) for _ in range(16)]
                augmented_images.append(image)

                embeddings = clip_extractor.extract_batch_embeddings(
                    augmented_images
                )
                quantum_result = analyze_from_embeddings(embeddings)

                render_quantum_results(quantum_result)

            except Exception as e:
                st.error(f"量子分析失败：{e}")

    # === 页脚 ===
    st.divider()
    st.markdown(
        "<div style='text-align: center; color: gray; font-size: 0.85em;'>"
        "建筑风格智能识别系统 | "
        f"CLIP {CLIP_MODEL_NAME} ({emb_dim}维) + SAM + 量子信息理论"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
