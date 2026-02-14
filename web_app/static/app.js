// ── ScreenTime Predictor: AJAX submit + animation ───────────────

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predict-form");
    const btnText = form.querySelector(".btn-text");
    const btnLoading = form.querySelector(".btn-loading");
    const btn = document.getElementById("btn-predict");
    const resultSection = document.getElementById("result-section");
    const resultHours = document.getElementById("result-hours");
    const resultMins = document.getElementById("result-mins");
    const resultDetail = document.getElementById("result-detail");

    // ── ส่งฟอร์มผ่าน AJAX ───────────────────────────────────────
    form.addEventListener("submit", async (e) => {
        e.preventDefault();

        btnText.style.display = "none";
        btnLoading.style.display = "inline";
        btn.disabled = true;

        try {
            const formData = new FormData(form);
            const response = await fetch("/", {
                method: "POST",
                body: formData,
            });

            const data = await response.json();

            if (data.success) {
                showResult(data);
            } else {
                showError(data.errors);
            }
        } catch (err) {
            console.error("Prediction error:", err);
            showError({ general: ["เกิดข้อผิดพลาด กรุณาลองใหม่อีกครั้ง"] });
        } finally {
            btnText.style.display = "inline";
            btnLoading.style.display = "none";
            btn.disabled = false;
        }
    });

    // ── แสดงผลลัพธ์พร้อม animation ──────────────────────────────
    function showResult(data) {
        resultSection.style.display = "block";

        setTimeout(() => {
            resultSection.scrollIntoView({ behavior: "smooth", block: "center" });
        }, 100);

        const card = resultSection.querySelector(".result-card");
        card.classList.remove("result-appear");
        void card.offsetWidth;
        card.classList.add("result-appear");

        animateNumber(resultHours, data.hours, 800);
        animateNumber(resultMins, data.mins, 800, true);

        resultDetail.textContent = `รวม ${data.minutes} นาที`;
    }

    // ── นับตัวเลขแบบ count-up ───────────────────────────────────
    function animateNumber(element, target, duration, padZero = false) {
        const start = parseInt(element.textContent) || 0;
        const startTime = performance.now();

        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = Math.round(start + (target - start) * eased);

            element.textContent = padZero ? String(current).padStart(2, "0") : current;

            if (progress < 1) {
                requestAnimationFrame(update);
            }
        }

        requestAnimationFrame(update);
    }

    // ── แสดง error ──────────────────────────────────────────────
    function showError(errors) {
        let msg = "กรุณาตรวจสอบข้อมูลที่กรอก:\n";
        for (const [field, msgs] of Object.entries(errors)) {
            msg += `- ${field}: ${msgs.join(", ")}\n`;
        }
        alert(msg);
    }
});
