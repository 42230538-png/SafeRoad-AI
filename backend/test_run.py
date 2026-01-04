from inference import run_inference

input_video = "uploads/test_video.mp4"        # خلي الفيديو داخل uploads/
output_video = "outputs/out_test.mp4"         # الفيديو الناتج رح يحفظ هنا

prob, label = run_inference(input_video, output_video)
print("Label:", label, "Probability:", prob)