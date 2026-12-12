import streamlit as st

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel


@st.cache_resource
def load_model():

    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name
    )

    model = PeftModel.from_pretrained(
        base_model,
        "./fantasy_lora_model"
    )

    return tokenizer, model


tokenizer, model = load_model()


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🏈 Fantasy Football Recommendation Assistant")

st.caption(
    "LoRA-adapted TinyLlama | Accuracy: 90% | Weighted F1: 0.91"
)

st.markdown(
    """
This application uses a LoRA-adapted TinyLlama model trained on historical NFL data.

Enter player statistics below to generate a fantasy football recommendation.
"""
)

st.divider()


# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

passing_yards = st.number_input(
    "Passing Yards",
    value=0.0
)

rushing_yards = st.number_input(
    "Rushing Yards",
    value=0.0
)

receiving_yards = st.number_input(
    "Receiving Yards",
    value=0.0
)

passing_tds = st.number_input(
    "Passing Touchdowns",
    value=0
)

rushing_tds = st.number_input(
    "Rushing Touchdowns",
    value=0
)


# --------------------------------------------------
# GENERATE
# --------------------------------------------------

if st.button("Generate Recommendation"):

    prompt = f"""
### Instruction

Passing Yards: {passing_yards}

Rushing Yards: {rushing_yards}

Receiving Yards: {receiving_yards}

Passing Touchdowns: {passing_tds}

Rushing Touchdowns: {rushing_tds}

Provide a fantasy football recommendation.

### Response

"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with st.spinner(
        "Generating recommendation..."
    ):

        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    recommendation = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # Remove prompt text from output

    if "### Response" in recommendation:
        recommendation = recommendation.split(
            "### Response"
        )[-1].strip()

    if "### Instruction" in recommendation:
        recommendation = recommendation.split(
            "### Instruction"
        )[0].strip()

    recommendation = recommendation.strip()

    st.subheader("Recommendation")

    if "Tier 1 Start" in recommendation:

        st.success(
            f"🏆 {recommendation}"
        )

    elif "Tier 2 Start" in recommendation:

        st.info(
            f"✅ {recommendation}"
        )

    elif "Flex Option" in recommendation:

        st.warning(
            f"⚠️ {recommendation}"
        )

    elif "Sit" in recommendation:

        st.error(
            f"🚫 {recommendation}"
        )

    else:

        st.info(
            f"⚪ {recommendation}"
        )