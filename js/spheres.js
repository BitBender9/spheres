const CUBE_HALF = 1                              // cube spans [-1,1]^3, width 2
const RADIUS = 0.15 * (2 * CUBE_HALF) / 2        // diameter = 0.15 * cube width
const GRAVITY = [0, -3, 0]
const ELASTICITY = 0.9
const N = 50
const RESET_MS = 15000
const MAX_DT = 0.1
const MAX_SPEED = 2

const WORLD_LIGHT = [0.4, 1.0, 0.3, 0]
const view = m4view([0, 1, 4.5], [0, 0, 0], [0, 1, 0])

let spheres = []
let lastMs = null
let lastReset = 0

async function setup()
{
    window.gl = document.querySelector('canvas').getContext('webgl2')
    const [vs, fs, sphere] = await Promise.all([
        loadText('glsl/vertex_shader.glsl'),
        loadText('glsl/fragment_shader.glsl'),
        loadJSON('json/sphere.json'),
    ])
    window.program = compile(vs, fs)
    gl.useProgram(program)
    window.sphereGeom = setupGeomery(sphere)
    gl.enable(gl.DEPTH_TEST)
    resetSpheres()
    window.addEventListener('resize', fillScreen)
    fillScreen()
    requestAnimationFrame(tick)
}

/**
 * Compiles two shaders, links them together, looks up their uniform locations,
 * and returns the result. Reports any shader errors to the console.
 *
 * @param {string} vs_source - the source code of the vertex shader
 * @param {string} fs_source - the source code of the fragment shader
 * @return {WebGLProgram} the compiled and linked program
 */
function compile(vs_source, fs_source) {
    const vs = gl.createShader(gl.VERTEX_SHADER)
    gl.shaderSource(vs, vs_source)
    gl.compileShader(vs)
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
        console.error(gl.getShaderInfoLog(vs))
        throw Error("Vertex shader compilation failed")
    }

    const fs = gl.createShader(gl.FRAGMENT_SHADER)
    gl.shaderSource(fs, fs_source)
    gl.compileShader(fs)
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
        console.error(gl.getShaderInfoLog(fs))
        throw Error("Fragment shader compilation failed")
    }

    const program = gl.createProgram()
    gl.attachShader(program, vs)
    gl.attachShader(program, fs)
    gl.linkProgram(program)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        console.error(gl.getProgramInfoLog(program))
        throw Error("Linking failed")
    }

    const uniforms = {}
    for(let i=0; i<gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i+=1) {
        let info = gl.getActiveUniform(program, i)
        uniforms[info.name] = gl.getUniformLocation(program, info.name)
    }
    program.uniforms = uniforms

    return program
}

function supplyDataBuffer(data, loc, mode)
{
    if (mode === undefined) mode = gl.STATIC_DRAW

    const buf = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, buf)
    const f32 = new Float32Array(data.flat())
    gl.bufferData(gl.ARRAY_BUFFER, f32, mode)

    gl.vertexAttribPointer(loc, data[0].length, gl.FLOAT, false, 0, 0)
    gl.enableVertexAttribArray(loc)

    return buf
}

function setupGeomery(geom)
{
    const triangleArray = gl.createVertexArray()
    gl.bindVertexArray(triangleArray)

    for(let i=0; i<geom.attributes.length; i+=1)
    {
        supplyDataBuffer(geom.attributes[i], i)
    }

    const indices = new Uint16Array(geom.triangles.flat())
    const indexBuffer = gl.createBuffer()
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW)

    return (
    {
        mode: gl.TRIANGLES,
        count: indices.length,
        type: gl.UNSIGNED_SHORT,
        vao: triangleArray
    })
}

function fillScreen()
{
    const canvas = document.querySelector('canvas')
    document.body.style.margin = '0'
    document.body.style.overflow = 'hidden'
    canvas.style.width = '100vw'
    canvas.style.height = '100vh'
    canvas.width = canvas.clientWidth
    canvas.height = canvas.clientHeight
    canvas.style.width = ''
    canvas.style.height = ''
    gl.viewport(0, 0, canvas.width, canvas.height)
    
    const aspect = canvas.width / canvas.height
    const fovy = aspect >= 1 ? 1.0 : 2 * Math.atan(Math.tan(0.5) / aspect)
    window.proj = m4perspNegZ(0.1, 20, fovy, canvas.width, canvas.height)
}

/** Random position (no overlaps), random velocity, and random color for each sphere */
function resetSpheres()
{
    const lim = CUBE_HALF - RADIUS
    const rnd = (lo, hi) => lo + Math.random() * (hi - lo)
    spheres = []
    while (spheres.length < N)
    {
        const pos = [rnd(-lim, lim), rnd(-lim, lim), rnd(-lim, lim)]
        if (spheres.some(s => mag(sub(s.pos, pos)) < 2 * RADIUS)) continue
        spheres.push({
            pos: pos,
            vel: [rnd(-MAX_SPEED, MAX_SPEED), rnd(-MAX_SPEED, MAX_SPEED), rnd(-MAX_SPEED, MAX_SPEED)],
            color: new Float32Array([Math.random(), Math.random(), Math.random(), 1]),
        })
    }
}

/** Advance the simulation by dt seconds with Euler integration, then collision resolution */
function step(dt)
{
    // Euler's method: p_new = p_old + v_old*dt; v_new = v_old + a_old*dt
    for (const s of spheres)
    {
        s.pos = add(s.pos, mul(s.vel, dt))
        s.vel = add(s.vel, mul(GRAVITY, dt))
    }

    // sphere-sphere collisions; each unordered pair (i<j) is handled once.
    // equal masses => w_i = w_j = 0.5
    const w = 0.5
    for (let i = 0; i < N; i += 1)
    {
        for (let j = i + 1; j < N; j += 1)
        {
            const a = spheres[i], b = spheres[j]
            const sep = sub(b.pos, a.pos)
            const dist2 = dot(sep, sep)
            if (dist2 >= 4 * RADIUS * RADIUS) continue

            const dist = Math.sqrt(dist2)
            const d = dist > 1e-9 ? div(sep, dist) : [0, 1, 0]   // unit vector from a toward b
            const s = dot(a.vel, d) - dot(b.vel, d)              // > 0 means approaching
            if (s > 0)
            {
                a.vel = sub(a.vel, mul(d, w * (1 + ELASTICITY) * s))
                b.vel = add(b.vel, mul(d, w * (1 + ELASTICITY) * s))
            }
            // also push apart so the overlap is removed
            const push = mul(d, (2 * RADIUS - dist) / 2)
            a.pos = sub(a.pos, push)
            b.pos = add(b.pos, push)
        }
    }

    // wall collisions: the wall is immovable (w = 1), so v_axis *= -e
    const lim = CUBE_HALF - RADIUS
    for (const s of spheres)
    {
        for (let k = 0; k < 3; k += 1)
        {
            if (s.pos[k] > lim)
            {
                s.pos[k] = lim
                if (s.vel[k] > 0) s.vel[k] *= -ELASTICITY
            }
            else if (s.pos[k] < -lim)
            {
                s.pos[k] = -lim
                if (s.vel[k] < 0) s.vel[k] *= -ELASTICITY
            }
        }
    }
}

function draw()
{
    // set view matrix, light position, etc
    gl.bindVertexArray(sphereGeom.vao)
    gl.uniformMatrix4fv(program.uniforms.p, false, proj)
    gl.uniform3fv(program.uniforms.lightdir, normalize(m4mul(view, WORLD_LIGHT).slice(0, 3)))
    gl.uniform3fv(program.uniforms.lightcolor, [1, 1, 1])
    gl.uniform3fv(program.uniforms.eyepos, [0, 0, 0])   // lighting done in view space

    gl.clearColor(1, 1, 1, 1)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)

    for (const s of spheres)
    {
        // create model matrix for this sphere
        const model = m4mul(m4trans(...s.pos), m4scale(RADIUS, RADIUS, RADIUS))
        // send color to GPU
        gl.uniform4fv(program.uniforms.color, s.color)
        // send model-view matrix to GPU
        gl.uniformMatrix4fv(program.uniforms.mv, false, m4mul(view, model))
        gl.drawElements(sphereGeom.mode, sphereGeom.count, sphereGeom.type, 0)
    }
}

function tick(milliseconds)
{
    if (lastMs === null)
    {
        lastMs = milliseconds
        lastReset = milliseconds
    }
    if (milliseconds - lastReset >= RESET_MS)
    {
        resetSpheres()
        lastReset = milliseconds
    }
    const dt = Math.min((milliseconds - lastMs) / 1000, MAX_DT)
    lastMs = milliseconds

    step(dt)
    draw()
    requestAnimationFrame(tick)
}

async function loadText(path)
{
    const res = await fetch(path)
    if (!res.ok)
    {
        throw Error('Failed to load ' + path + ' (open this page via http://localhost, not as a file)')
    }
    return res.text()
}

async function loadJSON(path)
{
    const res = await fetch(path, { cache: 'no-store' })
    if (!res.ok)
    {
        throw Error('Failed to load ' + path + ' (open this page via http://localhost, not as a file)')
    }
    return res.json()
}

window.addEventListener('load', setup)
