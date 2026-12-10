var socket = io();

let x = [], y = [];

Plotly.newPlot("chart", [{x: [], y: []}]);

socket.on("live_update", function(data){

    let t = new Date().toLocaleTimeString();

    x.push(t);
    y.push(data.performance);

    if(x.length > 20){
        x.shift(); y.shift();
    }

    Plotly.update("chart", {x:[x], y:[y]});

    document.getElementById("risk").innerHTML = data.risk;
});


function uploadFile(){
    let file = document.getElementById("fileInput").files[0];

    let fd = new FormData();
    fd.append("file", file);

    fetch("/upload", {method:"POST", body:fd})
    .then(res=>res.json())
    .then(d=>document.getElementById("status").innerText=d.message);
}


function trainModel(){
    fetch("/train")
    .then(res=>res.json())
    .then(d=>alert(JSON.stringify(d)));
}


function runEDA(type){

    fetch("/eda/" + type)
    .then(res=>res.json())
    .then(data=>{

        if(type !== "visualize"){
            document.getElementById("edaOutput").innerText =
                JSON.stringify(data, null, 2);
        }

        if(type === "visualize"){
            let div = document.getElementById("charts");
            div.innerHTML = "";

            for(let k in data){
                let img = document.createElement("img");
                img.src = "data:image/png;base64," + data[k];
                img.style.width = "400px";
                div.appendChild(img);
            }
        }
    });
}