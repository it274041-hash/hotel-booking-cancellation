
import streamlit as st
import pandas as pd
import joblib
import os

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)
@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "best_hotel_model.pkl"
    )
    return joblib.load(model_path)\
    

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


try:
    model = load_model()
except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.stop()


# 3. TITLE
st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Enter the hotel booking details below "
    "to predict whether the booking will be canceled."
)

st.info(
    "This application predicts hotel booking cancellation "
    "using a trained machine learning model."
)


# 4. INPUT FORM
with st.form("hotel_prediction_form"):

    # BOOKING INFORMATION
    st.header("1. Booking Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        hotel = st.selectbox(
            "Hotel Type",
            ["Resort Hotel", "City Hotel"]
        )

        lead_time = st.number_input(
            "Lead Time (Days)", 0, 1000, 30
        )

        arrival_date_year = st.selectbox(
            "Arrival Year", [2015, 2016, 2017]
        )

    with col2:
        arrival_date_month = st.selectbox(
            "Arrival Month",
            [
                "January", "February", "March", "April",
                "May", "June", "July", "August",
                "September", "October", "November", "December"
            ]
        )

        arrival_date_week_number = st.number_input(
            "Arrival Week Number", 1, 53, 25
        )

        arrival_date_day_of_month = st.number_input(
            "Arrival Day", 1, 31, 15
        )

    with col3:
        market_segment = st.selectbox(
            "Market Segment",
            [
                "Direct", "Corporate", "Online TA",
                "Offline TA/TO", "Complementary",
                "Groups", "Aviation", "Undefined"
            ]
        )

        distribution_channel = st.selectbox(
            "Distribution Channel",
            ["Direct", "Corporate", "TA/TO", "GDS", "Undefined"]
        )


    # STAY INFORMATION
    st.divider()
    st.header("2. Stay Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        stays_in_weekend_nights = st.number_input(
            "Weekend Nights", 0, 20, 1
        )

        stays_in_week_nights = st.number_input(
            "Week Nights", 0, 50, 2
        )

    with col2:
        adults = st.number_input(
            "Number of Adults", 0, 50, 2
        )

        children = st.number_input(
            "Number of Children", 0, 10, 0
        )

    with col3:
        babies = st.number_input(
            "Number of Babies", 0, 10, 0
        )

        meal = st.selectbox(
            "Meal Type",
            ["BB", "FB", "HB", "SC", "Undefined"]
        )


    # CUSTOMER INFORMATION
    st.divider()
    st.header("3. Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        country = st.selectbox(
            "Country",
            [
                "PRT", "GBR", "FRA", "ESP", "DEU",
                "ITA", "IRL", "USA", "BRA", "Other"
            ]
        )

        customer_type = st.selectbox(
            "Customer Type",
            [
                "Transient", "Transient-Party",
                "Contract", "Group"
            ]
        )

    with col2:
        is_repeated_guest = st.selectbox(
            "Repeated Guest",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        previous_cancellations = st.number_input(
            "Previous Cancellations", 0, 100, 0
        )

    with col3:
        previous_bookings_not_canceled = st.number_input(
            "Previous Successful Bookings", 0, 100, 0
        )

        booking_changes = st.number_input(
            "Booking Changes", 0, 100, 0
        )


    # ROOM INFORMATION
    st.divider()
    st.header("4. Room Information")

    col1, col2, col3 = st.columns(3)

    room_types = [
        "A", "B", "C", "D", "E", "F",
        "G", "H", "L", "P"
    ]

    with col1:
        reserved_room_type = st.selectbox(
            "Reserved Room Type", room_types
        )

    with col2:
        assigned_room_type = st.selectbox(
            "Assigned Room Type", room_types
        )

    with col3:
        deposit_type = st.selectbox(
            "Deposit Type",
            ["No Deposit", "Non Refund", "Refundable"]
        )


    # ADDITIONAL INFORMATION
    st.divider()
    st.header("5. Additional Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        days_in_waiting_list = st.number_input(
            "Days in Waiting List", 0, 365, 0
        )

        adr = st.number_input(
            "Average Daily Rate (ADR)",
            0.0, 1000.0, 100.0
        )

    with col2:
        required_car_parking_spaces = st.number_input(
            "Required Parking Spaces", 0, 10, 0
        )

    with col3:
        total_of_special_requests = st.number_input(
            "Total Special Requests", 0, 10, 0
        )


    # SUBMIT BUTTON
    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Booking Cancellation",
        use_container_width=True
    )


# 5. PREDICTION
if submitted:

    new_booking = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arrival_date_year,
        "arrival_date_month": arrival_date_month,
        "arrival_date_week_number": arrival_date_week_number,
        "arrival_date_day_of_month": arrival_date_day_of_month,
        "stays_in_weekend_nights": stays_in_weekend_nights,
        "stays_in_week_nights": stays_in_week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_bookings_not_canceled,
        "reserved_room_type": reserved_room_type,
        "assigned_room_type": assigned_room_type,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "days_in_waiting_list": days_in_waiting_list,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": required_car_parking_spaces,
        "total_of_special_requests": total_of_special_requests
    }])

    try:
        prediction = model.predict(new_booking)

        probabilities = model.predict_proba(new_booking)[0]

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("⚠️ Booking is Predicted to be CANCELED!")
        else:
            st.success("✅ Booking is Predicted NOT to be CANCELED!")

        st.subheader("Prediction Confidence")

        col1, col2 = st.columns(2)

        col1.metric(
            "Not Canceled",
            f"{probabilities[0] * 100:.2f}%"
        )

        col2.metric(
            "Canceled",
            f"{probabilities[1] * 100:.2f}%"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.warning(
            "If the error mentions converting text to float, "
            "your saved model needs preprocessing with OneHotEncoder. "
            "The model must be retrained as a complete preprocessing pipeline."
        )

