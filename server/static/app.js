Dropzone.autoDiscover = false;

function init() {
  const submitBtn = document.getElementById("submitBtn");
  const clearBtn = document.getElementById("clearBtn");
  const errorDiv = document.getElementById("error");
  const errorText = errorDiv ? errorDiv.querySelector("p") : null;
  const successMsg = document.getElementById("successMsg");
  const resultHolder = document.getElementById("resultHolder");
  const divClassTable = document.getElementById("divClassTable");

  function hideFeedback() {
    if (errorDiv) errorDiv.style.display = "none";
    if (successMsg) successMsg.style.display = "none";
    if (resultHolder) resultHolder.style.display = "none";
    if (divClassTable) divClassTable.style.display = "none";
  }

  function showError(msg) {
    if (errorText) errorText.textContent = msg;
    if (errorDiv) errorDiv.style.display = "block";
    if (successMsg) successMsg.style.display = "none";
    if (resultHolder) resultHolder.style.display = "none";
    if (divClassTable) divClassTable.style.display = "none";
  }

  let dz = new Dropzone("#dropzone", {
    url: "/",
    maxFiles: 1,
    addRemoveLinks: true,
    dictDefaultMessage: "Drop files here or click to upload",
    autoProcessQueue: false,
    method: "post",
  });

  dz.on("addedfile", function () {
    if (dz.files[1] != null) {
      dz.removeFile(dz.files[0]);
    }
  });

  dz.on("complete", function (file) {
    const reader = new FileReader();
    reader.onload = async function (event) {
      const imageData = event.target.result;
      const formData = new FormData();
      formData.append("image_data", imageData);

      try {
        const res = await fetch("/classify_image", {
          method: "POST",
          body: formData,
        });
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Classify";
        }

        if (!res.ok) {
          throw new Error("HTTP " + res.status);
        }

        const data = await res.json();
        if (!data || data.length === 0) {
          showError("Could not classify this image. The model needs one clear face with both eyes visible.");
          return;
        }

        let match = null;
        let bestScore = -1;
        for (let i = 0; i < data.length; ++i) {
          let maxScore = Math.max(...data[i].class_probability);
          if (maxScore > bestScore) {
            match = data[i];
            bestScore = maxScore;
          }
        }

        if (match) {
          if (errorDiv) errorDiv.style.display = "none";
          const playerCard = document.querySelector(`[data-player="${match.class}"]`);
          const playerName = playerCard ? (playerCard.querySelector("h4")?.textContent || match.class) : match.class;

          if (successMsg) {
            successMsg.textContent = `Identified ${playerName} with ${Math.round(bestScore)}% confidence!`;
            successMsg.style.display = "block";
          }
          if (resultHolder) {
            resultHolder.style.display = "block";
            resultHolder.innerHTML = playerCard ? playerCard.innerHTML : "";
          }
          if (divClassTable) {
            divClassTable.style.display = "block";
          }

          const classDictionary = match.class_dictionary;
          for (const personName in classDictionary) {
            const index = classDictionary[personName];
            const probabilityScore = match.class_probability[index];
            const scoreEl = document.getElementById("score_" + personName);
            if (scoreEl) scoreEl.textContent = probabilityScore;
          }
        }
      } catch (err) {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Classify";
        }
        showError("Server error during classification. Please try again.");
      }
    };
    reader.readAsDataURL(file);
  });

  submitBtn?.addEventListener("click", function () {
    if (!dz.files || dz.files.length === 0) {
      showError("Please select or drop an image file first before clicking Classify.");
      return;
    }
    submitBtn.disabled = true;
    submitBtn.textContent = "Classifying…";
    dz.processQueue();
  });

  clearBtn?.addEventListener("click", function () {
    dz.removeAllFiles();
    hideFeedback();
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = "Classify";
    }
  });
}

document.addEventListener("DOMContentLoaded", function () {
  init();
});
