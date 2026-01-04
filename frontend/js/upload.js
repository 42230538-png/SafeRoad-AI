const form = document.getElementById("uploadForm");
const statusText = document.getElementById("status");
const outputVideo = document.getElementById("outputVideo");
const resultSection = document.getElementById("resultSection");
const alertBox = document.getElementById("alertBox");
const spinner = document.getElementById("spinner");
const submitButton = form.querySelector("button");

form.addEventListener("submit", async (e) => {
    e.preventDefault();

    // UI: start processing
    statusText.innerText = "Processing video with AI...";
    spinner.style.display = "block";
    submitButton.disabled = true;
    submitButton.innerText = "Processing...";
    resultSection.style.display = "none";

    const formData = new FormData(form);

    try {
        const response = await fetch("http://127.0.0.1:8000/upload_and_process", {
            method: "POST",
            body: formData
        });

        if (!response.ok) throw new Error("Server error");

        const data = await response.json();
        

        // Show result
        resultSection.style.display = "block";

        const videoURL = "http://127.0.0.1:8000" + data.output_video_url;
        outputVideo.src = videoURL;
        outputVideo.load();

        if(data.accident ===true) {
            alertBox.className = "alert-box alert-accident";
            alertBox.innerHTML = `
                <i class="fa-solid fa-triangle-exclamation"></i>
                <strong>Accident detected</strong><br>
                 WhatsApp notification sent.
            `;
        } else {
            alertBox.className = "alert-box alert-normal";
            alertBox.innerHTML = `
                <i class="fa-solid fa-check"></i>
                <strong>Normal traffic detected</strong><br>
                No notification sent.
            `;
        }

        statusText.innerText = "Processing complete ✅";

    } catch (err) {
        console.error(err);
        statusText.innerText = "Error during processing ❌";
    }

    // UI: restore state
    spinner.style.display = "none";
    submitButton.disabled = false;
    submitButton.innerText = "Upload & Process";
});