
import os
import streamlit as st
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Marine Species Awareness Assistant",
    page_icon="🌊",
    layout="wide"
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.getenv(
    "MARINE_MODEL_DIR",
    "/content/drive/MyDrive/ese_genai"
)

GPT2_MODEL_DIR = os.getenv(
    "GPT2_MODEL_DIR",
    os.path.join(MODEL_DIR, "gpt2_marine")
)

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading GPT-2 model...")
def load_gpt2(path):
    from src.text_generation.gpt2_generator import MarineGPT2Generator
    return MarineGPT2Generator(path)


@st.cache_resource(show_spinner="Loading BERT model...")
def load_bert():
    from src.semantic_analysis.bert_analyzer import MarineSemanticAnalyzer
    return MarineSemanticAnalyzer()


@st.cache_resource(show_spinner="Loading image generation models...")
def load_image_generator(path):
    from src.image_generation.image_generator import MarineImageGenerator
    return MarineImageGenerator(base_path=path)


@st.cache_resource
def load_diffusion_gallery():
    from src.image_generation.diffusion_gallery import DiffusionGallery
    return DiffusionGallery()


@st.cache_resource
def load_evaluation():
    from evaluation.model_evaluation import MarineModelEvaluation
    return MarineModelEvaluation()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🌊 Marine Species Awareness Content Assistant")

st.markdown("""
Explore marine conservation using Generative AI and NLP.

This application combines text generation, semantic analysis,
experimental image generation and saved diffusion results.
""")

st.divider()

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

section = st.sidebar.selectbox(
    "Choose a feature",
    [
        "Home",
        "Marine Content Generation",
        "Semantic Analysis",
        "cGAN Image Generation",
        "VAE Image Generation",
        "Diffusion Gallery",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Applied Generative AI Project")
st.sidebar.caption("Marine Species Awareness")


# --------------------------------------------------
# HOME
# --------------------------------------------------

if section == "Home":

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Fish Species", "9")

    with col2:
        st.metric("Image Resolution", "64 × 64")

    with col3:
        st.metric("Diffusion Samples", "20")

    st.markdown("### Available Features")

    st.markdown("""
    - **Marine Content Generation:** Generate educational marine
      conservation content using fine-tuned GPT-2.
    - **Semantic Analysis:** Identify the most relevant marine
      conservation topic using BERT embeddings.
    - **cGAN:** Generate fish images conditioned on species labels.
    - **VAE:** Generate images from sampled latent vectors.
    - **Diffusion Gallery:** Explore previously generated diffusion
      samples using different experiment settings.
    - **Model Evaluation:** Review the recorded experimental scores.
    """)

    st.info(
        "Generated images and text are experimental outputs. "
        "They should not be treated as verified scientific information."
    )


# --------------------------------------------------
# GPT-2 TEXT GENERATION
# --------------------------------------------------

elif section == "Marine Content Generation":

    st.header("📝 Marine Conservation Content Generation")

    prompt = st.text_area(
        "Enter a marine conservation topic or starting sentence:",
        placeholder="Explain the effects of plastic pollution on marine life..."
    )

    col1, col2 = st.columns(2)

    with col1:
        max_tokens = st.slider(
            "Maximum new tokens", 30, 200, 120
        )

    with col2:
        temperature = st.slider(
            "Temperature", 0.1, 1.5, 0.8, 0.1
        )

    top_k = st.number_input(
        "Top-K",
        min_value=1,
        max_value=100,
        value=40
    )

    if st.button("Generate Content", type="primary"):

        if not prompt.strip():
            st.warning("Please enter a prompt.")
        elif not os.path.isdir(GPT2_MODEL_DIR):
            st.error(
                f"GPT-2 model directory not found: {GPT2_MODEL_DIR}"
            )
        else:
            try:
                generator = load_gpt2(GPT2_MODEL_DIR)

                with st.spinner("Generating marine content..."):
                    result = generator.generate(
                        prompt,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=int(top_k)
                    )

                st.success("Content generated!")
                st.markdown("### Generated Content")
                st.write(result)

            except Exception as e:
                st.error(f"Generation failed: {e}")


# --------------------------------------------------
# BERT SEMANTIC ANALYSIS
# --------------------------------------------------

elif section == "Semantic Analysis":

    st.header("🔎 Marine Conservation Semantic Analysis")

    user_text = st.text_area(
        "Enter text to analyze:",
        placeholder="Coral reefs are being damaged due to increasing ocean temperatures..."
    )

    if st.button("Analyze Text", type="primary"):

        if not user_text.strip():
            st.warning("Please enter some text.")
        else:
            try:
                analyzer = load_bert()

                with st.spinner("Analyzing text using BERT..."):
                    result = analyzer.analyze(user_text)

                st.success("Analysis completed!")

                st.subheader("Predicted Topic")

                st.markdown(
                    f"### {result['predicted_topic']}"
                )

                st.metric(
                    "Similarity Score",
                    result["similarity_score"]
                )

                st.subheader("Topic Similarity Scores")

                scores_df = pd.DataFrame(
                    list(result["all_scores"].items()),
                    columns=["Topic", "Similarity"]
                ).sort_values(
                    "Similarity",
                    ascending=False
                )

                st.bar_chart(
                    scores_df.set_index("Topic")
                )

                st.caption(
                    "Scores represent embedding similarity, "
                    "not calibrated classification probabilities."
                )

            except Exception as e:
                st.error(f"Analysis failed: {e}")


# --------------------------------------------------
# cGAN IMAGE GENERATION
# --------------------------------------------------

elif section == "cGAN Image Generation":

    st.header("🐠 Conditional GAN Image Generation")

    try:
        generator = load_image_generator(MODEL_DIR)

        species = st.selectbox(
            "Choose fish species",
            generator.classes
        )

        num_images = st.slider(
            "Number of images",
            min_value=1,
            max_value=10,
            value=4
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            value=8346
        )

        if st.button("Generate cGAN Images", type="primary"):

            with st.spinner("Generating fish images..."):
                images = generator.generate_cgan(
                    species,
                    num_images=num_images,
                    seed=int(seed)
                )

            st.success(f"Generated {num_images} images.")

            st.image(
                images,
                caption=[species] * num_images,
                width=180
            )

    except Exception as e:
        st.error(f"cGAN model loading failed: {e}")


# --------------------------------------------------
# VAE IMAGE GENERATION
# --------------------------------------------------

elif section == "VAE Image Generation":

    st.header("🎨 Variational Autoencoder Image Generation")

    try:
        generator = load_image_generator(MODEL_DIR)

        num_images = st.slider(
            "Number of images",
            min_value=1,
            max_value=10,
            value=4
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            value=8346
        )

        if st.button("Generate VAE Images", type="primary"):

            with st.spinner("Generating images using VAE..."):
                images = generator.generate_vae(
                    num_images=num_images,
                    seed=int(seed)
                )

            st.success(f"Generated {num_images} images.")

            st.image(
                images,
                caption="VAE Generated Image",
                width=180
            )

            st.caption(
                "These images are generated from random latent vectors. "
                "They are not conditioned on a particular fish species."
            )

    except Exception as e:
        st.error(f"VAE model loading failed: {e}")


# --------------------------------------------------
# DIFFUSION GALLERY
# --------------------------------------------------

elif section == "Diffusion Gallery":

    st.header("🌊 Stable Diffusion Results Gallery")

    try:
        gallery = load_diffusion_gallery()

        summary = gallery.get_settings_summary()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Samples", summary["total_samples"])
        col2.metric("Guidance Scales", len(summary["guidance_scales"]))
        col3.metric("Sampling Settings", len(summary["sampling_steps"]))

        prompt_id = st.selectbox(
            "Prompt identifier",
            summary["prompt_ids"]
        )

        guidance = st.selectbox(
            "Guidance scale",
            summary["guidance_scales"]
        )

        steps = st.selectbox(
            "Sampling steps",
            summary["sampling_steps"]
        )

        samples = gallery.filter_samples(
            prompt_id=prompt_id,
            guidance_scale=guidance,
            sampling_steps=steps
        )

        st.subheader("Matching Generated Images")

        if samples:
            columns = st.columns(min(4, len(samples)))

            for i, sample in enumerate(samples):
                with columns[i % len(columns)]:
                    image = gallery.load_sample(sample["filename"])

                    st.image(
                        image,
                        caption=sample["filename"],
                        use_container_width=True
                    )
        else:
            st.info("No matching images found.")

        st.caption(
            "This gallery displays saved experiment results. "
            "It does not perform new diffusion generation."
        )

    except Exception as e:
        st.error(f"Diffusion gallery failed: {e}")


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif section == "Model Evaluation":

    st.header("📊 Model Evaluation")

    try:
        evaluator = load_evaluation()
        results = evaluator.get_summary()

        st.metric(
            "Models Evaluated",
            results["model_count"]
        )

        scores_df = pd.DataFrame(
            list(results["scores"].items()),
            columns=["Model", "Recorded Score"]
        )

        st.subheader("Recorded Experimental Scores")

        st.bar_chart(
            scores_df.set_index("Model")
        )

        st.dataframe(
            scores_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These are the recorded experimental values. "
            "Their meaning and whether higher or lower is better "
            "depend on the original evaluation metric."
        )

    except Exception as e:
        st.error(f"Evaluation results could not be loaded: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Marine Species Awareness Content Assistant | "
    "Applied Generative AI Project | 2026"
)
