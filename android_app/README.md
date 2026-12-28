# Android Application (`android_app/`)

This Android Gradle project wraps the **AI Enabled Concrete Defect Detection and Repair Advisor App** with camera (`CAMERA`), gallery (`READ_MEDIA_IMAGES` / `READ_MEDIA_VIDEO`), and PDF report download support.

## Important Requirement: Works When Your Laptop Is Switched Off
To run independently on Android phones while your laptop is switched off:
1. Deploy the Python Flask + MobileNetV3 ONNX backend (`app.py`, `model/mobilenetv3_small_100.onnx`, `model/hardened_mobilenetv3_5class_model.joblib`, `requirements.txt`, `data/`, `templates/`, `static/`) to a cloud host with HTTPS (such as Render, Railway, or Hugging Face Spaces).
2. Update `APP_BASE_URL` in `android_app/app/build.gradle` from `"http://127.0.0.1:5000/"` to your live HTTPS URL (for example `"https://your-app.onrender.com/"`).
3. Build the `.apk` using Android Studio (`Build -> Build Bundle(s) / APK(s) -> Build APK(s)`) or push this repository to GitHub to run `.github/workflows/android-apk.yml`.
