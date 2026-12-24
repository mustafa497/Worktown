/**
 * Workhall WhatsApp Realism & Anti-Detection Engine (Phase 5)
 * 
 * Mathematical models for human physiology simulation:
 * 1. Log-normal motor typing delay (Box-Muller transform).
 * 2. Dynamic queue compression under concurrent load.
 * 3. Human reading delay and inter-burst hesitation pacing.
 */

/**
 * Standard Normal Variate generator via Box-Muller transform.
 * Produces Z ~ N(0, 1)
 */
export function randomNormal() {
    let u1 = 0, u2 = 0;
    while (u1 === 0) u1 = Math.random();
    while (u2 === 0) u2 = Math.random();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Generates log-normally distributed durations.
 * In human motor biology, keypress intervals, reading hesitation, and cognitive pauses
 * follow a log-normal distribution: ln(X) ~ N(ln(median), sigma^2).
 * 
 * @param {number} medianMs - Target median duration in milliseconds.
 * @param {number} sigma - Shape parameter (dispersion). Default: 0.22 for typing.
 * @param {number} minMs - Hard floor to prevent impossibly fast actions.
 * @param {number} maxMs - Hard ceiling to prevent excessive stalls.
 * @returns {number} Integer duration in milliseconds.
 */
export function randomLogNormal(medianMs, sigma = 0.22, minMs = 45, maxMs = 250) {
    const mu = Math.log(medianMs);
    const z = randomNormal();
    const val = Math.exp(mu + sigma * z);
    return Math.min(Math.max(Math.round(val), minMs), maxMs);
}

/**
 * Computes dynamic queue congestion index (lambda) and compression multiplier.
 * 
 * Under zero or low load (totalLoad <= 0):
 *   lambda = 0.0, compressionMultiplier = 1.0 (natural leisurely human pace).
 * Under high load (e.g. 4+ waiting chats):
 *   lambda -> 1.0, compressionMultiplier -> 0.55 (operator accelerates typing/reading by up to 45%).
 * 
 * @param {number} activeCount - Currently active concurrent typing slots.
 * @param {number} queueDepth - Number of customer chats waiting in queue.
 * @returns {{ activeCount: number, queueDepth: number, totalLoad: number, lambda: number, compressionMultiplier: number }}
 */
export function calculateCongestionMetrics(activeCount, queueDepth) {
    const totalLoad = Math.max(0, (activeCount + queueDepth) - 1);
    const lambda = Math.min(1.0, totalLoad / 4.0); // Clamped between 0.0 and 1.0
    const compressionMultiplier = Math.max(0.55, 1.0 - (0.45 * lambda)); // 1.0 down to 0.55

    return {
        activeCount,
        queueDepth,
        totalLoad,
        lambda,
        compressionMultiplier
    };
}

/**
 * Computes typing duration budget based on character count and system load.
 * 
 * @param {number} charCount - Length of the text bubble.
 * @param {number} lambda - Congestion index (0.0 to 1.0).
 * @param {number} compressionMultiplier - Compression factor (0.55 to 1.0).
 * @returns {{ msPerChar: number, totalTypingTime: number, totalCycles: number }}
 */
export function calculateTypingBudget(charCount, lambda = 0.0, compressionMultiplier = 1.0) {
    // Median human typing speed: 82 ms/char (approx 65-75 WPM)
    const msPerChar = randomLogNormal(82, 0.22, 50, 140);
    const rawTypingTime = Math.round(charCount * msPerChar * compressionMultiplier);

    // Dynamic ceiling and floor based on queue congestion
    const minFloor = Math.round(3500 - (lambda * 1500)); // 3,500ms down to 2,000ms
    const maxCeil = Math.round(32000 - (lambda * 24000)); // 32,000ms down to 8,000ms
    const totalTypingTime = Math.min(Math.max(rawTypingTime, minFloor), maxCeil);

    // Human burst count
    let totalCycles = charCount < 50 ? 1 : charCount < 170 ? (Math.random() < 0.5 ? 2 : 3) : (Math.random() < 0.5 ? 2 : 3);
    if (lambda > 0.5 && totalCycles > 2) {
        totalCycles = 2; // Tighter burst consolidation under heavy load
    }

    return {
        msPerChar,
        totalTypingTime,
        totalCycles
    };
}

/**
 * Computes human reading delay before blue ticks are sent.
 * 
 * @param {number} wordCount - Word count of the incoming customer message.
 * @param {number} compressionMultiplier - Compression factor (0.55 to 1.0).
 * @returns {number} Milliseconds delay before opening chat and sending read receipt.
 */
export function calculateReadingDelay(wordCount, compressionMultiplier = 1.0) {
    const baseReadDelay = randomLogNormal(2600, 0.22, 1600, 4000);
    const lengthScaledDelay = Math.min(wordCount * 160, 3000);
    const totalReadingDelay = Math.max(1200, Math.round((baseReadDelay + lengthScaledDelay) * compressionMultiplier));
    return totalReadingDelay;
}

/**
 * Computes inter-chat staggering gap before blue ticks are sent across separate chats.
 * 
 * @param {number} compressionMultiplier - Compression factor (0.55 to 1.0).
 * @returns {number} Milliseconds minimum gap between blue ticks across chats.
 */
export function calculateStaggerGap(compressionMultiplier = 1.0) {
    const rawGap = randomLogNormal(2400, 0.25, 1200, 3600);
    return Math.max(800, Math.round(rawGap * compressionMultiplier));
}

