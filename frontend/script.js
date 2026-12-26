
const API_URL = "https://ppi-neural-network-api.onrender.com/predict";

const sequence1Input = document.getElementById("sequence1");
const sequence2Input = document.getElementById("sequence2");

const count1 = document.getElementById("count1");
const count2 = document.getElementById("count2");

const predictButton = document.getElementById("predictButton");
const errorMessage = document.getElementById("errorMessage");

const resultSection = document.getElementById("resultSection");

const resultTitle = document.getElementById("resultTitle");
const resultDescription = document.getElementById("resultDescription");
const resultIcon = document.getElementById("resultIcon");

const modelScore = document.getElementById("modelScore");
const scoreBar = document.getElementById("scoreBar");

const predictedClass = document.getElementById("predictedClass");
const threshold = document.getElementById("threshold");


// Standard amino acid alphabet
const VALID_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY";


// Clean and validate protein sequence
function cleanSequence(rawSequence) {

    let sequence = rawSequence.trim();

    // Remove FASTA header
    sequence = sequence
        .split(/\r?\n/)
        .filter(line => !line.trim().startsWith(">"))
        .join("");

    // Remove whitespace and convert to uppercase
    sequence = sequence
        .replace(/\s+/g, "")
        .toUpperCase();

    if (!sequence) {
        throw new Error("Please enter a protein sequence.");
    }

    const invalidCharacters = [
        ...new Set(
            [...sequence].filter(
                aa => !VALID_AMINO_ACIDS.includes(aa)
            )
        )
    ];

    if (invalidCharacters.length > 0) {
        throw new Error(
            "Invalid amino acid characters: " +
            invalidCharacters.join(", ")
        );
    }

    return sequence;
}


// Update amino acid counter
function updateCounter(input, counter) {

    try {
        const sequence = cleanSequence(input.value);

        counter.textContent =
            `${sequence.length} amino acids`;

    } catch {
        const rawLength = input.value
            .replace(/^>.*$/gm, "")
            .replace(/\s/g, "")
            .length;

        counter.textContent =
            `${rawLength} characters`;
    }
}


sequence1Input.addEventListener("input", () => {
    updateCounter(sequence1Input, count1);
});

sequence2Input.addEventListener("input", () => {
    updateCounter(sequence2Input, count2);
});


// Clear sequence fields
function clearSequence(number) {

    if (number === 1) {
        sequence1Input.value = "";
        updateCounter(sequence1Input, count1);
    } else {
        sequence2Input.value = "";
        updateCounter(sequence2Input, count2);
    }

    hideError();
}


// Error display
function showError(message) {

    errorMessage.textContent = message;
    errorMessage.style.display = "block";
}

function hideError() {

    errorMessage.textContent = "";
    errorMessage.style.display = "none";
}


// Prediction function
async function predictInteraction() {

    hideError();

    resultSection.classList.add("hidden");

    let sequence1;
    let sequence2;

    try {

        sequence1 = cleanSequence(sequence1Input.value);
        sequence2 = cleanSequence(sequence2Input.value);

    } catch (error) {

        showError(error.message);
        return;
    }


    // Loading state
    predictButton.disabled = true;
    predictButton.innerHTML = "Analyzing proteins...";


    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                sequence1: sequence1,
                sequence2: sequence2
            })

        });


        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.detail || "Prediction request failed."
            );
        }

        if (!data.success || !data.prediction) {
            throw new Error("Invalid prediction response.");
        }


        // Extract model output
        const result = data.prediction;

        const score = Number(result.model_score);
        const classValue = Number(result.model_class);

        if (
            !Number.isFinite(score) ||
            score < 0 ||
            score > 1 ||
            ![0, 1].includes(classValue)
        ) {
            throw new Error("Invalid model prediction output.");
        }


        // Display score
        modelScore.textContent = score.toFixed(4);

        scoreBar.style.width = `${score * 100}%`;

        predictedClass.textContent = classValue;

        threshold.textContent =
            Number(result.threshold).toFixed(2);


        // Do not claim biological interaction until
        // training label mapping has been verified.
        if (result.label_mapping_verified !== true) {

            resultIcon.textContent = "🧬";

            resultTitle.textContent =
                "Model Prediction Completed";

            resultDescription.textContent =
                `The model returned class ${classValue}. ` +
                "Biological interaction interpretation is pending label verification.";

        } else {

            // This branch requires a verified, documented
            // label mapping from the backend.
            resultIcon.textContent =
                classValue === 0 ? "✅" : "❌";

            resultTitle.textContent =
                classValue === 0
                    ? "Interaction Detected"
                    : "No Interaction Detected";

            resultDescription.textContent =
                "Prediction based on the verified model label mapping.";
        }


        // Show result
        resultSection.classList.remove("hidden");

        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {

        showError(
            error.message ||
            "Unable to connect to the prediction server."
        );

    } finally {

        predictButton.disabled = false;

        predictButton.innerHTML =
            "<span>Analyze Protein Interaction</span><span>→</span>";
    }
}


// Connect button to prediction function
predictButton.addEventListener(
    "click",
    predictInteraction
);
