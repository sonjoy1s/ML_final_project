import pandas as pd
import pickle
import gradio as gr

#Load model
with open("mobile_price_lr_model.pkl", "rb") as file:
    model = pickle.load(file)

#Main Logic
def predict_price_range(
    battery_power, blue, clock_speed, dual_sim, fc, four_g,
    int_memory, m_dep, mobile_wt, n_cores, pc,
    px_height, px_width, ram, sc_h, sc_w,
    talk_time, three_g, touch_screen, wifi
):
    data = {
        "battery_power": [battery_power],
        "blue": [blue],
        "clock_speed": [clock_speed],
        "dual_sim": [dual_sim],
        "fc": [fc],
        "four_g": [four_g],
        "int_memory": [int_memory],
        "m_dep": [m_dep],
        "mobile_wt": [mobile_wt],
        "n_cores": [n_cores],
        "pc": [pc],
        "px_height": [px_height],
        "px_width": [px_width],
        "ram": [ram],
        "sc_h": [sc_h],
        "sc_w": [sc_w],
        "talk_time": [talk_time],
        "three_g": [three_g],
        "touch_screen": [touch_screen],
        "wifi": [wifi]
    }

    input_df = pd.DataFrame(data)
    prediction = model.predict(input_df)[0]

    mapping = {
        0: "Low Cost",
        1: "Medium Cost",
        2: "High Cost",
        3: "Very High Cost"
    }

    return mapping[prediction]

#interface part

apps = gr.Interface(
    fn=predict_price_range,
    inputs=[
        gr.Number(label="Battery Power"),
        gr.Radio([0, 1], label="Bluetooth"),
        gr.Number(label="Clock Speed"),
        gr.Radio([0, 1], label="Dual SIM"),
        gr.Number(label="Front Camera"),
        gr.Radio([0, 1], label="4G"),
        gr.Number(label="Internal Memory"),
        gr.Number(label="Mobile Depth"),
        gr.Number(label="Mobile Weight"),
        gr.Number(label="CPU Cores"),
        gr.Number(label="Primary Camera"),
        gr.Number(label="Pixel Height"),
        gr.Number(label="Pixel Width"),
        gr.Number(label="RAM"),
        gr.Number(label="Screen Height"),
        gr.Number(label="Screen Width"),
        gr.Number(label="Talk Time"),
        gr.Radio([0, 1], label="3G"),
        gr.Radio([0, 1], label="Touch Screen"),
        gr.Radio([0, 1], label="WiFi"),
    ],
    outputs=gr.Label(label="Predicted Price Range"),
    title="Mobile Price Range Predictor"
)


# Launch the app
apps.launch(share=True)
