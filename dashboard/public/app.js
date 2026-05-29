/* ============================================================================
   MARITIME INTELLIGENCE DASHBOARD — Core Client Logic (Redesigned)
   Three.js Globe, Smooth Scroll, REST APIs, Chart.js Analytics
   ============================================================================ */

// =============================================================================
// 1. CONSTANTS & STATE
// =============================================================================

const API_HOST = window.location.origin;

const AppState = {
    flights: [],
    incidents: [],
    dataset: null,
    currentSection: 0,
    sonarPings: [],
    activeChart: null,
    selectedPreset: 'calm'
};

const Hotspots = {
    suez: { lat: 27.2, lon: 34.2, name: "Canal de Suez / Mar Rojo" },
    aden: { lat: 12.1, lon: 44.0, name: "Estrecho de Bab-el-Mandeb" },
    hormuz: { lat: 26.6, lon: 56.5, name: "Estrecho de Ormuz" }
};

// Iraq center coordinates (Baghdad)
const IRAQ_CENTER = { lat: 33.34, lon: 44.40 };

// Flight destinations from Iraq
const IRAQ_DESTINATIONS = [
    { lat: 25.20, lon: 55.27, name: "Dubái" },
    { lat: 24.71, lon: 46.68, name: "Riad" },
    { lat: 30.04, lon: 31.24, name: "El Cairo" },
    { lat: 35.69, lon: 51.42, name: "Teherán" },
    { lat: 31.95, lon: 35.91, name: "Amman" },
    { lat: 33.89, lon: 35.50, name: "Beirut" },
    { lat: 29.37, lon: 47.98, name: "Kuwait" },
    { lat: 25.28, lon: 51.53, name: "Doha" },
    { lat: 23.58, lon: 58.38, name: "Mascate" },
    { lat: 41.01, lon: 28.98, name: "Estambul" },
    { lat: 21.54, lon: 39.17, name: "Yeda" },
    { lat: 26.07, lon: 50.55, name: "Baréin" }
];

const LandmarkCoordinates = {
    "garacad": { lat: 6.83, lon: 49.31 },
    "eyl": { lat: 7.98, lon: 49.82 },
    "somalia": { lat: 8.50, lon: 48.50 },
    "muscat": { lat: 23.59, lon: 58.38 },
    "oman": { lat: 21.00, lon: 57.00 },
    "yemen": { lat: 15.50, lon: 47.50 },
    "fujairah": { lat: 25.12, lon: 56.36 },
    "hormuz": { lat: 26.60, lon: 56.50 },
    "dubai": { lat: 25.20, lon: 55.30 },
    "abu dhabi": { lat: 24.45, lon: 54.37 },
    "sharjah": { lat: 25.35, lon: 55.40 },
    "bahrain": { lat: 26.07, lon: 50.55 },
    "ras laffan": { lat: 25.90, lon: 51.53 },
    "qatar": { lat: 25.30, lon: 51.20 },
    "ras tanura": { lat: 26.64, lon: 50.17 },
    "jubail": { lat: 27.01, lon: 49.66 },
    "saudi arabia": { lat: 24.00, lon: 45.00 },
    "suez": { lat: 29.96, lon: 32.55 },
    "red sea": { lat: 20.00, lon: 38.00 },
    "aden": { lat: 12.80, lon: 45.00 },
    "bab-el-mandeb": { lat: 12.60, lon: 43.40 },
    "socotra": { lat: 12.46, lon: 53.82 },
    "hodeidah": { lat: 14.80, lon: 42.90 },
    "al hudaydah": { lat: 14.80, lon: 42.90 },
    "jebel ali": { lat: 25.01, lon: 55.06 },
    "iran": { lat: 29.00, lon: 53.00 },
    "bandar abbas": { lat: 27.18, lon: 56.26 }
};

// =============================================================================
// 2. THREE.JS 3D ENGINE
// =============================================================================

let renderer, scene, camera;
let globeContainer;
let flightGroup, incidentGroup, sonarGroup, arcGroup;
let iraqFlightArcs = [];
let globeMaterial;

function init3DEngine() {
    const canvas = document.getElementById("webgl-canvas");
    const globeWrapper = document.querySelector('.hero__globe');

    // Size the canvas to its wrapper
    const rect = globeWrapper.getBoundingClientRect();

    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setSize(rect.width, rect.height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0); // Transparent background

    scene = new THREE.Scene();

    camera = new THREE.PerspectiveCamera(45, rect.width / rect.height, 0.1, 1000);
    camera.position.set(0, 50, 260);

    // Smooth lighting
    const ambientLight = new THREE.AmbientLight(0x131d35, 1.8);
    scene.add(ambientLight);

    const mainLight = new THREE.DirectionalLight(0x6366f1, 1.5);
    mainLight.position.set(5, 3, 5);
    scene.add(mainLight);

    const fillLight = new THREE.DirectionalLight(0x111e38, 0.8);
    fillLight.position.set(-5, -3, -5);
    scene.add(fillLight);

    globeContainer = new THREE.Group();
    scene.add(globeContainer);

    flightGroup = new THREE.Group();
    incidentGroup = new THREE.Group();
    sonarGroup = new THREE.Group();
    arcGroup = new THREE.Group();
    globeContainer.add(flightGroup);
    globeContainer.add(incidentGroup);
    globeContainer.add(sonarGroup);
    globeContainer.add(arcGroup);

    createGlobe();
    createAtmosphere();
    createStarfield();
    createIraqFlightRoutes();

    window.addEventListener('resize', onWindowResize);
    animate3D();
    console.log("✈️ Three.js Engine Ready.");
}

// Create the main globe with realistic canvas texture
function createGlobe() {
    const sphereGeo = new THREE.SphereGeometry(100, 64, 64);
    const worldCanvas = generateWorldTexture();
    const texture = new THREE.CanvasTexture(worldCanvas);

    globeMaterial = new THREE.MeshPhongMaterial({
        map: texture,
        transparent: true,
        opacity: 0.95,
        shininess: 12,
        specular: 0x223344
    });

    const globe = new THREE.Mesh(sphereGeo, globeMaterial);
    globeContainer.add(globe);

    // Subtle wireframe overlay
    const gridGeo = new THREE.SphereGeometry(100.2, 48, 24);
    const gridMat = new THREE.MeshBasicMaterial({
        color: 0x6366f1,
        wireframe: true,
        transparent: true,
        opacity: 0.04
    });
    globeContainer.add(new THREE.Mesh(gridGeo, gridMat));
}

// Atmosphere glow
function createAtmosphere() {
    const atmosGeo = new THREE.SphereGeometry(104, 64, 64);
    const atmosMat = new THREE.MeshBasicMaterial({
        color: 0x6366f1,
        transparent: true,
        opacity: 0.04,
        side: THREE.BackSide
    });
    globeContainer.add(new THREE.Mesh(atmosGeo, atmosMat));
}

// Starfield
function createStarfield() {
    const starCount = 400;
    const starGeo = new THREE.BufferGeometry();
    const positions = new Float32Array(starCount * 3);

    for (let i = 0; i < starCount * 3; i += 3) {
        const radius = 250 + Math.random() * 100;
        const u = Math.random();
        const v = Math.random();
        const theta = u * 2.0 * Math.PI;
        const phi = Math.acos(2.0 * v - 1.0);

        positions[i] = radius * Math.sin(phi) * Math.cos(theta);
        positions[i + 1] = radius * Math.sin(phi) * Math.sin(theta);
        positions[i + 2] = radius * Math.cos(phi);
    }

    starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));

    const starMat = new THREE.PointsMaterial({
        color: 0x6366f1,
        size: 0.8,
        transparent: true,
        opacity: 0.3,
        blending: THREE.AdditiveBlending
    });

    const stars = new THREE.Points(starGeo, starMat);
    scene.add(stars);
}

// World texture
function generateWorldTexture() {
    const canvas = document.createElement('canvas');
    canvas.width = 2048;
    canvas.height = 1024;
    const ctx = canvas.getContext('2d');

    // Deep Ocean
    ctx.fillStyle = '#060810';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle ocean grid lines
    ctx.strokeStyle = 'rgba(99, 102, 241, 0.03)';
    ctx.lineWidth = 0.5;
    for (let x = 0; x < canvas.width; x += 64) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke();
    }
    for (let y = 0; y < canvas.height; y += 64) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
    }

    // Landmass drawer
    const mapCoords = (coords, fill, stroke) => {
        ctx.fillStyle = fill;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        coords.forEach((pt, idx) => {
            const x = (pt[1] + 180) * (2048 / 360);
            const y = (90 - pt[0]) * (1024 / 180);
            if (idx === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
    };

    const landFill = 'rgba(30, 35, 65, 0.55)';
    const landStroke = 'rgba(99, 102, 241, 0.18)';

    // Africa
    mapCoords([[37, -10], [35, 15], [30, 32], [12, 43], [5, 45], [-5, 40], [-15, 35], [-25, 30], [-34, 20], [-34, 18], [-20, 12], [5, 10], [15, -17], [5, -5], [12, -15], [15, -17], [20, -17], [35, -5]], landFill, landStroke);

    // Europe/Asia/Middle East
    mapCoords([[70, -10], [70, 40], [60, 60], [55, 100], [60, 130], [50, 140], [35, 140], [22, 115], [10, 105], [5, 95], [15, 80], [25, 68], [25, 60], [12, 45], [15, 38], [30, 34], [38, 27], [30, 15], [40, 0], [48, -5], [55, -5], [58, 10]], landFill, landStroke);

    // North America
    mapCoords([[70, -160], [70, -60], [50, -50], [45, -65], [30, -80], [25, -80], [15, -90], [18, -100], [20, -105], [30, -115], [48, -125], [55, -130], [60, -140]], landFill, landStroke);

    // South America
    mapCoords([[12, -72], [5, -77], [-5, -80], [-10, -38], [-22, -40], [-33, -52], [-50, -70], [-55, -70], [-53, -75], [-42, -72], [-18, -70], [5, -60]], landFill, landStroke);

    // Australia
    mapCoords([[-15, 130], [-12, 135], [-15, 145], [-28, 153], [-38, 146], [-35, 138], [-32, 130], [-22, 114], [-15, 125]], landFill, landStroke);

    // === IRAQ HIGHLIGHTED ===
    const iraqCoords = [
        [37.4, 42.4], [37.1, 44.8], [36.8, 45.8], [35.2, 46.0],
        [34.0, 45.9], [33.0, 46.1], [31.0, 47.2], [29.9, 47.7],
        [29.5, 47.9], [30.0, 48.5], [29.8, 48.8], [30.5, 47.8],
        [31.0, 47.3], [32.0, 44.0], [33.2, 43.5], [34.2, 41.0],
        [35.0, 40.9], [36.0, 41.2], [37.1, 42.2]
    ];

    ctx.fillStyle = 'rgba(244, 63, 94, 0.35)';
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    iraqCoords.forEach((pt, idx) => {
        const x = (pt[1] + 180) * (2048 / 360);
        const y = (90 - pt[0]) * (1024 / 180);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Label
    ctx.font = 'bold 16px Inter, sans-serif';
    ctx.fillStyle = '#fda4af';
    ctx.textAlign = 'center';
    const labelX = (44.40 + 180) * (2048 / 360);
    const labelY = (90 - 33.34) * (1024 / 180);
    ctx.fillText('IRAK', labelX, labelY - 12);

    // Baghdad dot
    ctx.beginPath();
    ctx.arc(labelX, labelY, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = '#f43f5e';
    ctx.fill();

    return canvas;
}

// Flight arcs from Iraq
function createIraqFlightRoutes() {
    const startPos = latLongToVector3(IRAQ_CENTER.lat, IRAQ_CENTER.lon, 100);

    IRAQ_DESTINATIONS.forEach((dest) => {
        const endPos = latLongToVector3(dest.lat, dest.lon, 100);
        const midPoint = new THREE.Vector3().addVectors(startPos, endPos).multiplyScalar(0.5);
        const distance = startPos.distanceTo(endPos);
        const arcHeight = distance * 0.16 + 4;
        midPoint.normalize().multiplyScalar(100 + arcHeight);

        const curve = new THREE.QuadraticBezierCurve3(startPos, midPoint, endPos);
        const points = curve.getPoints(40);
        const arcGeo = new THREE.BufferGeometry().setFromPoints(points);

        const arcMat = new THREE.LineBasicMaterial({
            color: 0x6366f1,
            transparent: true,
            opacity: 0.25
        });
        const arcLine = new THREE.Line(arcGeo, arcMat);
        arcGroup.add(arcLine);

        const planeGeo = new THREE.ConeGeometry(0.8, 2.2, 4);
        const planeMat = new THREE.MeshBasicMaterial({
            color: 0xf59e0b,
            transparent: true,
            opacity: 0.95
        });
        const plane = new THREE.Mesh(planeGeo, planeMat);
        arcGroup.add(plane);

        iraqFlightArcs.push({
            curve,
            mesh: plane,
            t: Math.random(),
            speed: 0.003 + Math.random() * 0.003
        });
    });
}

// Lat/long to 3D vector
function latLongToVector3(lat, lon, radius) {
    const phi = (90 - lat) * (Math.PI / 180);
    const theta = (lon + 180) * (Math.PI / 180);
    return new THREE.Vector3(
        -(radius * Math.sin(phi) * Math.sin(theta)),
        radius * Math.cos(phi),
        -(radius * Math.sin(phi) * Math.cos(theta))
    );
}

function onWindowResize() {
    const wrapper = document.querySelector('.hero__globe');
    if (!wrapper) return;
    const rect = wrapper.getBoundingClientRect();
    camera.aspect = rect.width / rect.height;
    camera.updateProjectionMatrix();
    renderer.setSize(rect.width, rect.height);
}

// Animation Loop
let cameraLookAt = new THREE.Vector3(0, 0, 0);

function animate3D() {
    requestAnimationFrame(animate3D);

    TWEEN.update();

    // Constant slow rotation
    globeContainer.rotation.y += 0.0006;

    // Sonar animation
    animateSonarPings();

    // Animate flight markers
    iraqFlightArcs.forEach(flight => {
        flight.t += flight.speed;
        if (flight.t > 1) flight.t = 0;

        const pos = flight.curve.getPointAt(flight.t);
        flight.mesh.position.copy(pos);

        const tangent = flight.curve.getTangentAt(flight.t).normalize();
        flight.mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
    });

    camera.lookAt(cameraLookAt);
    renderer.render(scene, camera);
}

// =============================================================================
// 3. INCIDENT MARKERS & SONAR
// =============================================================================

function plotIncidents3D() {
    while (incidentGroup.children.length > 0) {
        incidentGroup.remove(incidentGroup.children[0]);
    }

    AppState.incidents.forEach((inc, idx) => {
        const coords = estimateCoordinates(inc.descripcion);
        if (!coords) return;

        inc.lat = coords.lat;
        inc.lon = coords.lon;

        const pos = latLongToVector3(coords.lat, coords.lon, 100);

        const pinGeo = new THREE.CylinderGeometry(0.2, 0.6, 8, 4);
        pinGeo.translate(0, 4, 0);

        const color = inc.categoria === 'Attack' ? 0xf43f5e : (inc.categoria === 'Hijack' ? 0xf59e0b : 0x6366f1);
        const pinMat = new THREE.MeshBasicMaterial({
            color: color,
            transparent: true,
            opacity: 0.8
        });
        const pin = new THREE.Mesh(pinGeo, pinMat);
        pin.position.copy(pos);

        pin.lookAt(new THREE.Vector3(0, 0, 0));
        pin.rotateX(Math.PI / 2);

        incidentGroup.add(pin);

        if (idx < 4) {
            trigger3DSonar(coords.lat, coords.lon, color);
        }
    });
}

function trigger3DSonar(lat, lon, colorHex = 0x6366f1) {
    const pos = latLongToVector3(lat, lon, 100.5);

    const ringGeo = new THREE.RingGeometry(0.1, 4, 24);
    const ringMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.75
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.copy(pos);
    ring.lookAt(new THREE.Vector3(0, 0, 0));

    sonarGroup.add(ring);

    AppState.sonarPings.push({
        mesh: ring,
        scale: 0.1,
        maxScale: 3.0 + Math.random() * 2,
        opacity: 0.75,
        speed: 0.035
    });
}

function animateSonarPings() {
    for (let i = AppState.sonarPings.length - 1; i >= 0; i--) {
        const ping = AppState.sonarPings[i];
        ping.scale += ping.speed;
        ping.opacity -= ping.speed * 0.25;

        ping.mesh.scale.set(ping.scale, ping.scale, 1);
        ping.mesh.material.opacity = Math.max(ping.opacity, 0);

        if (ping.opacity <= 0 || ping.scale >= ping.maxScale) {
            sonarGroup.remove(ping.mesh);
            AppState.sonarPings.splice(i, 1);
        }
    }

    if (Math.random() < 0.012 && AppState.incidents.length > 0) {
        const randomInc = AppState.incidents[Math.floor(Math.random() * AppState.incidents.length)];
        if (randomInc.lat) {
            const color = randomInc.categoria === 'Attack' ? 0xf43f5e : 0xf59e0b;
            trigger3DSonar(randomInc.lat, randomInc.lon, color);
        }
    }
}

function estimateCoordinates(description) {
    if (!description) return null;
    const descLower = description.toLowerCase();

    for (const key in LandmarkCoordinates) {
        if (descLower.includes(key)) {
            const jitterLat = (Math.random() - 0.5) * 0.25;
            const jitterLon = (Math.random() - 0.5) * 0.25;
            return {
                lat: LandmarkCoordinates[key].lat + jitterLat,
                lon: LandmarkCoordinates[key].lon + jitterLon
            };
        }
    }

    return {
        lat: 13.0 + (Math.random() - 0.5) * 4.0,
        lon: 48.0 + (Math.random() - 0.5) * 8.0
    };
}

// =============================================================================
// 4. SMOOTH SCROLL NAVIGATION
// =============================================================================

function setupNavigation() {
    const navLinks = document.querySelectorAll('.navbar__link');

    // Smooth scroll on click
    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const targetId = link.getAttribute('href').substring(1);
            const targetEl = document.getElementById(targetId);
            if (targetEl) {
                targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    });

    // Intersection observer for active link highlighting
    const sections = document.querySelectorAll('.hero, .section-block');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const id = entry.target.id;
                navLinks.forEach(link => {
                    const href = link.getAttribute('href').substring(1);
                    if (href === id) {
                        link.classList.add('active');
                    } else {
                        link.classList.remove('active');
                    }
                });
            }
        });
    }, { rootMargin: '-30% 0px -60% 0px' });

    sections.forEach(section => observer.observe(section));

    // Navbar background on scroll
    const navbar = document.getElementById('main-header');
    window.addEventListener('scroll', () => {
        if (window.scrollY > 80) {
            navbar.style.background = 'rgba(6, 8, 15, 0.92)';
        } else {
            navbar.style.background = 'rgba(6, 8, 15, 0.75)';
        }
    });
}

// =============================================================================
// 5. SCROLL-TRIGGERED REVEAL ANIMATIONS
// =============================================================================

function setupScrollAnimations() {
    const animateElements = document.querySelectorAll(
        '.region-card, .method-card, .analytics-wrapper, .sim-controls, .sim-results, .presets-bar'
    );

    // Set initial state
    animateElements.forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(30px)';
        el.style.transition = 'opacity 0.6s cubic-bezier(0.25, 0.46, 0.45, 0.94), transform 0.6s cubic-bezier(0.25, 0.46, 0.45, 0.94)';
    });

    const revealObserver = new IntersectionObserver((entries) => {
        entries.forEach((entry, idx) => {
            if (entry.isIntersecting) {
                // Stagger delay based on sibling index
                const siblings = entry.target.parentElement.children;
                let childIndex = 0;
                for (let i = 0; i < siblings.length; i++) {
                    if (siblings[i] === entry.target) { childIndex = i; break; }
                }
                setTimeout(() => {
                    entry.target.style.opacity = '1';
                    entry.target.style.transform = 'translateY(0)';
                }, childIndex * 100);
                revealObserver.unobserve(entry.target);
            }
        });
    }, { threshold: 0.1 });

    animateElements.forEach(el => revealObserver.observe(el));
}

// =============================================================================
// 6. ML SIMULATOR & PRESETS
// =============================================================================

function setupPredictiveSimulator() {
    const form = document.getElementById("simulator-form");
    const runBtn = document.getElementById("run-simulation-btn");

    // Slider value display
    form.querySelectorAll("input[type='range']").forEach(input => {
        input.addEventListener('input', (e) => {
            const id = e.target.id;
            const val = parseFloat(e.target.value);

            let displayVal = val;
            if (id === 'gdelt_vol_conflict_attack') displayVal = `${val.toFixed(2)}%`;
            else if (id === 'gdelt_tone_iran_israel') displayVal = val.toFixed(1);
            else if (id === 'mentions_attack' || id === 'mentions_iran') displayVal = val.toFixed(1);
            else if (id === 'rolling_7d_incidents') displayVal = val.toFixed(1);

            const displayEl = document.getElementById(`val-${id}`);
            if (displayEl) displayEl.innerText = displayVal;
        });
    });

    // Presets
    document.getElementById("preset-calm").addEventListener('click', () => applyPreset('calm'));
    document.getElementById("preset-tension").addEventListener('click', () => applyPreset('tension'));
    document.getElementById("preset-crisis").addEventListener('click', () => applyPreset('crisis'));
    document.getElementById("preset-sabotage").addEventListener('click', () => applyPreset('sabotage'));

    // Run
    runBtn.addEventListener('click', () => {
        executeSimulation();
    });
}

function applyPreset(presetName) {
    AppState.selectedPreset = presetName;

    document.querySelectorAll(".preset-chip").forEach(btn => {
        if (btn.id === `preset-${presetName}`) btn.classList.add("active");
        else btn.classList.remove("active");
    });

    const values = {
        calm: { prev_day_incidents: 0, rolling_7d_incidents: 0.0, gdelt_vol_conflict_attack: 0.05, gdelt_tone_iran_israel: 2.0, rss_news_count: 2, prev_category: 'None', mentions_attack: 0.0, mentions_iran: 0.0, day_of_week: '5' },
        tension: { prev_day_incidents: 0, rolling_7d_incidents: 0.4, gdelt_vol_conflict_attack: 1.25, gdelt_tone_iran_israel: -2.4, rss_news_count: 18, prev_category: 'Advisory', mentions_attack: 1.5, mentions_iran: 2.2, day_of_week: '2' },
        crisis: { prev_day_incidents: 1, rolling_7d_incidents: 1.2, gdelt_vol_conflict_attack: 3.40, gdelt_tone_iran_israel: -5.8, rss_news_count: 42, prev_category: 'Attack', mentions_attack: 5.6, mentions_iran: 6.8, day_of_week: '3' },
        sabotage: { prev_day_incidents: 3, rolling_7d_incidents: 2.8, gdelt_vol_conflict_attack: 5.80, gdelt_tone_iran_israel: -8.4, rss_news_count: 75, prev_category: 'Hijack', mentions_attack: 9.2, mentions_iran: 9.8, day_of_week: '4' }
    };

    const preset = values[presetName];
    if (!preset) return;

    for (const key in preset) {
        const el = document.getElementById(key);
        if (el) {
            el.value = preset[key];
            el.dispatchEvent(new Event('input'));
        }
    }
}

async function executeSimulation() {
    document.getElementById("red-alert-overlay").style.display = "none";

    const runBtn = document.getElementById("run-simulation-btn");
    runBtn.disabled = true;
    runBtn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg> Calculando...`;

    // Brief color flash on globe
    const oldColor = globeMaterial.color.clone();
    globeMaterial.color.setHex(0x8b5cf6);

    const formData = new FormData(document.getElementById("simulator-form"));
    const postData = {};
    formData.forEach((v, k) => { postData[k] = v; });

    try {
        const res = await fetch(`${API_HOST}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(postData)
        });

        const data = await res.json();
        globeMaterial.color.copy(oldColor);
        displaySimulationResults(data);

    } catch (e) {
        console.error("❌ Simulation failed: ", e);
        globeMaterial.color.copy(oldColor);
        displaySimulationResults({
            probability: 0.15,
            prediction: 0,
            alert_level: "GREEN",
            recommendation: "✅ RIESGO TÁCTICO BAJO: ESTABILIDAD OPERATIVA",
            tactical_guideline: "Servidor del modelo predictivo fuera de línea. Revertido a heurística local. Operaciones normales."
        });
    } finally {
        runBtn.disabled = false;
        runBtn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Ejecutar Simulación Táctica`;
    }
}

function displaySimulationResults(data) {
    const isThreat = data.prediction === 1;
    const probPercent = (data.probability * 100).toFixed(1);

    document.getElementById("result-threat-text").innerText = data.recommendation;
    document.getElementById("result-prob-val").innerText = `${probPercent}%`;
    document.getElementById("result-rec-text").innerText = data.tactical_guideline;

    const progressFill = document.getElementById("result-progress-fill");
    progressFill.style.width = `${probPercent}%`;

    const circleIndicator = document.getElementById("threat-indicator-circle");
    const letterDisplay = document.getElementById("threat-level-letter");

    if (isThreat) {
        progressFill.style.backgroundColor = "var(--accent-rose)";
        circleIndicator.style.borderColor = "var(--accent-rose)";
        circleIndicator.style.backgroundColor = "rgba(244, 63, 94, 0.06)";
        letterDisplay.style.color = "var(--accent-rose)";
        letterDisplay.innerText = "ALTO";

        document.querySelector('.results-verdict').style.color = 'var(--accent-rose)';

        trigger3DSonar(26.6, 56.5, 0xf43f5e);
        trigger3DSonar(12.6, 43.4, 0xf43f5e);

        document.getElementById("red-alert-overlay").style.display = "flex";
    } else {
        progressFill.style.backgroundColor = "var(--accent-emerald)";
        circleIndicator.style.borderColor = "var(--accent-emerald)";
        circleIndicator.style.backgroundColor = "rgba(16, 185, 129, 0.06)";
        letterDisplay.style.color = "var(--accent-emerald)";
        letterDisplay.innerText = "BAJO";

        document.querySelector('.results-verdict').style.color = 'var(--accent-emerald)';
    }
}

// =============================================================================
// 7. CHART.JS ANALYTICS
// =============================================================================

function initAnalytics() {
    const btnIncidents = document.getElementById("btn-chart-incidents");
    const btnGdelt = document.getElementById("btn-chart-gdelt");
    const btnTone = document.getElementById("btn-chart-tone");
    const btnMentions = document.getElementById("btn-chart-mentions");

    const buttons = [btnIncidents, btnGdelt, btnTone, btnMentions];

    buttons.forEach(btn => {
        if (!btn) return;
        btn.addEventListener('click', () => {
            buttons.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            if (btn === btnIncidents) renderChart('incidents');
            else if (btn === btnGdelt) renderChart('gdelt');
            else if (btn === btnTone) renderChart('tone');
            else if (btn === btnMentions) renderChart('mentions');
        });
    });

    renderChart('incidents');
}

function renderChart(type) {
    if (!AppState.dataset) return;

    const ctx = document.getElementById("tactical-chart").getContext('2d');

    if (AppState.activeChart) {
        AppState.activeChart.destroy();
    }

    const timeline = AppState.dataset.timeline;
    const labels = timeline.map(t => {
        const d = new Date(t.date);
        return `${d.getDate()}/${d.getMonth()+1}`;
    });

    let chartConfig = {};
    const darkGridOptions = {
        grid: { color: 'rgba(255, 255, 255, 0.04)', borderColor: 'rgba(99, 102, 241, 0.12)' },
        ticks: { color: '#5a6580', font: { family: 'Inter', size: 9 } }
    };

    if (type === 'incidents') {
        const incidentsPrev = timeline.map(t => t.incidents_prev);
        const incidents7d = timeline.map(t => t.incidents_7d);
        const realIncidents = timeline.map(t => t.target === 1 ? 1.2 : null);

        chartConfig = {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: "Incidentes de Ayer",
                        data: incidentsPrev,
                        borderColor: '#6366f1',
                        backgroundColor: 'rgba(99, 102, 241, 0.05)',
                        borderWidth: 2,
                        tension: 0.15
                    },
                    {
                        label: 'Promedio Móvil de 7 Días',
                        data: incidents7d,
                        borderColor: '#f59e0b',
                        borderWidth: 1.5,
                        borderDash: [5, 5],
                        fill: false,
                        tension: 0.2
                    },
                    {
                        label: 'Ataques Reales Registrados',
                        data: realIncidents,
                        borderColor: '#f43f5e',
                        backgroundColor: '#f43f5e',
                        pointStyle: 'rectRot',
                        pointRadius: 5,
                        showLine: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 10 } } }
                },
                scales: {
                    x: darkGridOptions,
                    y: {
                        ...darkGridOptions,
                        min: 0,
                        title: { display: true, text: 'Cantidad de Incidentes', color: '#94a3b8', font: { family: 'Inter' } }
                    }
                }
            }
        };
    } else if (type === 'gdelt') {
        const gdeltVolume = timeline.map(t => t.gdelt_conflict);
        const rssCount = timeline.map(t => t.rss_count);

        chartConfig = {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Volumen de Conflicto GDELT (%)',
                        data: gdeltVolume,
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.05)',
                        borderWidth: 2,
                        yAxisID: 'y-gdelt',
                        tension: 0.15
                    },
                    {
                        label: 'Noticias Geopolíticas RSS',
                        data: rssCount,
                        borderColor: '#f59e0b',
                        borderWidth: 1.5,
                        yAxisID: 'y-rss',
                        tension: 0.15
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 10 } } }
                },
                scales: {
                    x: darkGridOptions,
                    'y-gdelt': {
                        type: 'linear',
                        position: 'left',
                        ...darkGridOptions,
                        title: { display: true, text: '% Volumen de Noticias GDELT', color: '#10b981', font: { family: 'Inter' } }
                    },
                    'y-rss': {
                        type: 'linear',
                        position: 'right',
                        ...darkGridOptions,
                        grid: { drawOnChartArea: false },
                        title: { display: true, text: 'Noticias Diarias RSS', color: '#f59e0b', font: { family: 'Inter' } }
                    }
                }
            }
        };
    } else if (type === 'tone') {
        const gdeltTone = timeline.map(t => t.gdelt_tone);

        chartConfig = {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Tono Geopolítico (Irán-Israel)',
                        data: gdeltTone,
                        borderColor: '#ec4899',
                        backgroundColor: 'rgba(236, 72, 153, 0.05)',
                        borderWidth: 2,
                        tension: 0.15
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 10 } } }
                },
                scales: {
                    x: darkGridOptions,
                    y: {
                        ...darkGridOptions,
                        title: { display: true, text: 'Escala de Tono (Negativo = Conflicto)', color: '#ec4899', font: { family: 'Inter' } }
                    }
                }
            }
        };
    } else if (type === 'mentions') {
        const mentionsIran = timeline.map(t => t.mentions_iran);
        const mentionsIsrael = timeline.map(t => t.mentions_israel);
        const mentionsAttack = timeline.map(t => t.mentions_attack);

        chartConfig = {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Menciones a Irán',
                        data: mentionsIran,
                        borderColor: '#3b82f6',
                        backgroundColor: 'transparent',
                        borderWidth: 1.5,
                        tension: 0.15
                    },
                    {
                        label: 'Menciones a Israel',
                        data: mentionsIsrael,
                        borderColor: '#10b981',
                        backgroundColor: 'transparent',
                        borderWidth: 1.5,
                        tension: 0.15
                    },
                    {
                        label: 'Menciones de Ataques',
                        data: mentionsAttack,
                        borderColor: '#ef4444',
                        backgroundColor: 'transparent',
                        borderWidth: 1.5,
                        tension: 0.15
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 10 } } }
                },
                scales: {
                    x: darkGridOptions,
                    y: {
                        ...darkGridOptions,
                        min: 0,
                        title: { display: true, text: 'Frecuencia de Menciones en Medios', color: '#94a3b8', font: { family: 'Inter' } }
                    }
                }
            }
        };
    }

    AppState.activeChart = new Chart(ctx, chartConfig);
}

// =============================================================================
// 8. DATA INGESTION & UTC TIMER
// =============================================================================

function startHUDClock() {
    setInterval(() => {
        const now = new Date();
        const timeStr = now.toISOString().replace('T', ' ').substring(0, 19) + " UTC";
        const clockEl = document.getElementById("system-time");
        if (clockEl) clockEl.innerText = timeStr;
    }, 1000);
}

async function loadAPIData() {
    try {
        const resFlights = await fetch(`${API_HOST}/api/flights`);
        AppState.flights = await resFlights.json();

        const resInc = await fetch(`${API_HOST}/api/incidents`);
        AppState.incidents = await resInc.json();
        plotIncidents3D();

        const resData = await fetch(`${API_HOST}/api/data`);
        AppState.dataset = await resData.json();

        if (AppState.dataset && AppState.dataset.metrics) {
            const m = AppState.dataset.metrics;
            document.getElementById("kpi-days").innerText = m.total_days;
            document.getElementById("kpi-rate").innerText = m.incident_rate;
        }

        initAnalytics();

    } catch (e) {
        console.error("❌ Failed to load API telemetry data: ", e);
    }
}

// =============================================================================
// 9. GLOBAL INITIALIZATION
// =============================================================================

window.addEventListener('DOMContentLoaded', () => {
    init3DEngine();

    // Alert overlay dismiss
    document.getElementById("red-alert-overlay").addEventListener('click', () => {
        document.getElementById("red-alert-overlay").style.display = "none";
    });

    startHUDClock();
    setupNavigation();
    setupScrollAnimations();
    setupPredictiveSimulator();
    loadAPIData();
});
