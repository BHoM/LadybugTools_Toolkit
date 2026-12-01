/*
 * This file is part of the Buildings and Habitats object Model (BHoM)
 * Copyright (c) 2015 - 2026, the respective contributors. All rights reserved.
 *
 * Each contributor holds copyright over their respective contributions.
 * The project versioning (Git) records all such contribution source information.
 *                                           
 *                                                                              
 * The BHoM is free software: you can redistribute it and/or modify         
 * it under the terms of the GNU Lesser General Public License as published by  
 * the Free Software Foundation, either version 3.0 of the License, or          
 * (at your option) any later version.                                          
 *                                                                              
 * The BHoM is distributed in the hope that it will be useful,              
 * but WITHOUT ANY WARRANTY; without even the implied warranty of               
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the                 
 * GNU Lesser General Public License for more details.                          
 *                                                                            
 * You should have received a copy of the GNU Lesser General Public License     
 * along with this code. If not, see <https://www.gnu.org/licenses/lgpl-3.0.html>.      
 */

using System;
using System.Collections.Generic;
using System.Text;
using System.Drawing;
using BH.oM.Adapter;
using BH.oM.Base.Attributes;
using System.ComponentModel;

namespace BH.oM.LadybugTools
{
    [Description("Command that, when executed with the LadybugToolsAdapter, simulates Condensation Risk and outputs a heatmap.\nOutput is a string of either the path to the image (if OutputLocation is not set) or the base 64 string representation of it.")]
    public class FacadeCondensationRiskCommand : ISimulationCommand
    {
        [Description("The path to an EPW file.")]
        public virtual FileSettings EPWFile { get; set; } = new FileSettings();

        [Description("The list of temperature thresholds to use, expressed in the selected UnitSystem (degrees Celsius for SI, degrees Fahrenheit for Imperial). If no values are provided, default values of [10,7,4,1,-2,-5] will be used.")]
        public virtual List<double> Thresholds { get; set; } = new List<double>{10, 7, 4, 1, -2, -5};

        [Description("Set to true to return a heatmap, or set to false to return a chart and table.")]
        public virtual bool Heatmap { get; set; } = true;

        [Description("Full file path (with file name) to save the plot to. Leave blank to output a base 64 string representation of the image instead.")]
        public virtual string OutputLocation { get; set; } = "";

        [DisplayText("Unit System")]
        [Description("The system of units used when presenting the plot. When Imperial, the dry-bulb temperature data is shown in degrees Fahrenheit and the Thresholds are interpreted as degrees Fahrenheit; when SI, both are in degrees Celsius.")]
        public virtual UnitSystem UnitSystem { get; set; } = UnitSystem.SI;
    }
}


