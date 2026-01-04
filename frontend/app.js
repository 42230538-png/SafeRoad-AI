const form = document.getElementById("uploadForm");
const statusText = document.getElementById("status");
const outputVideo = document.getElementById("outputVideo");

form.addEventListener("submit", async (e) => {
    e.preventDefault();

    statusText.innerHTML = "Uploading and processing... ⏳";
    statusText.style.color = "black";

    const formData = new FormData(form);

    try {
        const response = await fetch("http://127.0.0.1:8000/upload_and_process", {
            method: "POST",
            body: formData
        });

        const data = await response.json();  
        console.log("BACKEND RESPONSE:",data); // 🔹 BACKEND RESPONSE

        // ================================
        // ✅ WRITE YOUR CODE HERE ⬇️⬇️⬇️
        // ================================

        if (data.accident===true) {
            statusText.innerHTML = "🚨 Accident detected! Notification sent.";
            statusText.style.color = "red";
        } else {
            statusText.innerHTML = "✅ Normal traffic detected. No alert needed.";
            statusText.style.color = "green";
        }

        // ================================
        // SHOW PROCESSED VIDEO
        // ================================

        outputVideo.src = "http://127.0.0.1:8000" + data.output_video_url;
        outputVideo.style.display = "block";
        outputVideo.load();

    } catch (error) {
        console.error(error);
        statusText.innerHTML = "❌ Error during processing.";
        statusText.style.color = "red";
    }
});