const recordButton = document.getElementById("recordButton");
const stopButton = document.getElementById("stopButton");
const statusMessage = document.getElementById("statusMessage");
const transcript = document.getElementById("transcript");
const answer = document.getElementById("answer");
const audioPlayer = document.getElementById("audioPlayer");

let mediaRecorder;
let recordedChunks = [];

const setStatus = (message) => {
  statusMessage.textContent = message;
};

const resetOutput = () => {
  transcript.textContent = "—";
  answer.textContent = "—";
  audioPlayer.removeAttribute("src");
};

recordButton.addEventListener("click", async () => {
  resetOutput();
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  mediaRecorder = new MediaRecorder(stream);
  recordedChunks = [];

  mediaRecorder.addEventListener("dataavailable", (event) => {
    if (event.data.size > 0) {
      recordedChunks.push(event.data);
    }
  });

  mediaRecorder.addEventListener("stop", async () => {
    const blob = new Blob(recordedChunks, { type: "audio/webm" });
    const formData = new FormData();
    formData.append("audio", blob, "recording.webm");

    setStatus("Transcribing and retrieving answer...");

    try {
      const response = await fetch("/ask", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error("Request failed");
      }
      const data = await response.json();
      transcript.textContent = data.transcript || "—";
      answer.textContent = data.answer || "—";
      if (data.audio) {
        const audioBlob = new Blob([
          Uint8Array.from(atob(data.audio), (c) => c.charCodeAt(0)),
        ], { type: "audio/wav" });
        audioPlayer.src = URL.createObjectURL(audioBlob);
        audioPlayer.play();
      }
      setStatus("Ready.");
    } catch (error) {
      setStatus("Something went wrong while processing your request.");
    }
  });

  mediaRecorder.start();
  recordButton.disabled = true;
  stopButton.disabled = false;
  setStatus("Recording...");
});

stopButton.addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
    mediaRecorder.stream.getTracks().forEach((track) => track.stop());
  }
  recordButton.disabled = false;
  stopButton.disabled = true;
  setStatus("Processing...");
});
