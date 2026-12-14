-- Export the current Studio selection to the local verification process.
local HttpService = game:GetService("HttpService")
local Selection = game:GetService("Selection")
local toolbar = plugin:CreateToolbar("Scene DSL")
local button = toolbar:CreateButton("Verify selection", "Export selected parts to sdsl", "")

local function serialize(part)
    local attrs = {}
    for key, value in pairs(part:GetAttributes()) do
        if type(value) == "string" then
            attrs[key] = { String = value }
        end
    end
    local s = part.Size
    local props = {
        Size = {s.X, s.Y, s.Z},
        CFrame = {part.CFrame:GetComponents()},
        CanCollide = part.CanCollide,
        Tags = part:GetTags(),
    }
    if next(attrs) then
        props.Attributes = attrs
    end
    return {
        ClassName = part:IsA("SpawnLocation") and "SpawnLocation" or "Part",
        Name = part.Name,
        Properties = props,
    }
end

button.Click:Connect(function()
    local parts, seen = {}, {}
    local function visit(obj)
        if obj:IsA("BasePart") and not seen[obj] then
            seen[obj] = true
            table.insert(parts, serialize(obj))
        end
    end
    for _, root in ipairs(Selection:Get()) do
        visit(root)
        for _, obj in ipairs(root:GetDescendants()) do
            visit(obj)
        end
    end
    if #parts == 0 then
        warn("Select at least one part")
        return
    end
    local model = {ClassName = "Model", Children = parts}
    local selection = Selection:Get()
    if #selection == 1 and selection[1]:GetAttribute("sdsl") then
        model.Properties = {Attributes = {sdsl = {String = selection[1]:GetAttribute("sdsl")}}}
    end
    local result = HttpService:RequestAsync({
        Url = "http://127.0.0.1:41981/selection",
        Method = "POST",
        Headers = {["Content-Type"] = "application/json", ["X-Scene-DSL"] = "studio"},
        Body = HttpService:JSONEncode(model),
    })
    if result.Success then
        print(result.Body)
    else
        warn(result.Body)
    end
end)
